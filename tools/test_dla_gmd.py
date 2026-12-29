"""CPU reference checks for GMD, without importing the DeepSpeed training stack."""
import importlib
import math
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch
import torch.nn.functional as F

pkg = types.ModuleType("_dla_gmd_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "distillm")]
sys.modules[pkg.__name__] = pkg
dla = importlib.import_module("_dla_gmd_test.dlakd")
gmd = importlib.import_module("_dla_gmd_test.dla_gmd")
torch.set_num_threads(2)


class GMDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.labels = torch.tensor([[1, -100, 3], [0, 2, -100]])
        self.mask = self.labels.ne(-100)
        self.logits = torch.randn(2, 3, 7, dtype=torch.double, requires_grad=True)
        self.teacher = torch.randn(2, 3, 7, dtype=torch.double, requires_grad=True)
        components = tuple(torch.randn(4, 5, dtype=torch.double, requires_grad=True) for _ in range(5))
        self.features = dla.DLAFeatures(
            components, torch.stack(components).sum(0), torch.rand(5, dtype=torch.double),
            1e-5, True, torch.randn(7, 5, dtype=torch.double, requires_grad=True),
        )
        self.m = 8
        p = self.teacher.detach()[self.mask].softmax(-1)
        self.samples = (torch.multinomial(p, self.m, replacement=True),
                        torch.randn(4, self.m, 5, dtype=torch.double))

    def reference(self, logits, sigma, estimator, temperature=1., alpha=-5., lam=0., samples=None, interp=1.):
        """Independent dense direct-distance/autograd reference."""
        log_p = self.teacher.detach()[self.mask].log_softmax(-1)
        log_q = (logits[self.mask] / temperature).log_softmax(-1)
        if lam == 0.:
            log_r = log_q
        elif lam == 1.:
            log_r = log_p + logits[self.mask] * 0.
        elif alpha >= 1.:
            log_r = (lam * log_p + (1-lam) * log_q).log_softmax(-1)
        else:
            power = (1-alpha) / 2.
            r = (lam * log_p.exp().pow(power) + (1-lam) * log_q.exp().pow(power)).pow(1/power)
            log_r = (r / r.sum(-1, keepdim=True)).log()
        b = self.features.normalized_chunk(0, int(self.mask.sum()), torch.double).detach()
        centered = b - b.mean(1, keepdim=True)
        w = self.features.unembedding.detach()
        scale = (centered.square().sum((1, 2)) + 1e-8) * w.square().sum() / w.shape[0]
        phi = (w @ centered.transpose(1, 2)) / scale.sqrt()[:, None, None]
        if torch.is_tensor(sigma):
            sigma = sigma[:, None, None]
        indices, noise = self.samples if samples is None else samples
        z = phi.gather(1, indices[..., None].expand(-1, -1, phi.shape[-1])) + sigma*noise
        k = -(z[:, :, None, :] - phi[:, None, :, :]).square().sum(-1)/(2*sigma**2)
        log_joint_p, log_joint_r = log_p[:, None, :] + k, log_r[:, None, :] + k
        log_P, log_Q = log_joint_p.logsumexp(-1), log_joint_r.logsumexp(-1)
        fkl = (log_p.exp()*(log_p-log_r)).sum(-1).mean()
        if estimator == "direct":
            return (1-interp)*fkl + interp*(log_P-log_Q).mean()
        log_post_p = log_joint_p - log_P.unsqueeze(-1)
        log_post_r = log_joint_r - log_Q.unsqueeze(-1)
        gmd_value = fkl - (log_post_p.exp()*(log_post_p-log_post_r)).sum(-1).mean()
        return (1-interp)*fkl + interp*gmd_value

    def loss(self, **kwargs):
        opts = dict(sigma=0.1, num_samples=self.m, fixed_samples=self.samples)
        opts.update(kwargs)
        return gmd.dla_gmd(self.logits, self.teacher, self.labels, self.features, **opts)

    def test_dense_value_and_gradient_context_and_vocab_chunks(self):
        for estimator in ("chain", "direct"):
            for sigma in (0.005, 0.1, 0.8):
                for temperature, alpha, lam in ((1., -5., 0.), (2., -5., .5), (2., 1., .3), (2., -5., 1.)):
                    expected = self.reference(self.logits, sigma, estimator, temperature, alpha, lam)
                    expected_grad = torch.autograd.grad(expected, self.logits)[0]
                    for c, v in ((1, 0), (3, 2), (20, 20), (2, 1)):
                        with self.subTest(estimator=estimator, sigma=sigma, lam=lam, c=c, v=v):
                            actual, stats = self.loss(sigma=sigma, estimator=estimator, student_temp=temperature,
                                                      amid_alpha=alpha, amid_lam=lam, context_chunk=c,
                                                      vocab_chunk=v, return_stats=True)
                            torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-8)
                            actual_grad = torch.autograd.grad(actual, self.logits)[0]
                            torch.testing.assert_close(actual_grad, expected_grad, atol=2e-9, rtol=2e-8)
                            self.assertEqual(stats[0].item(), 4)
                            torch.testing.assert_close(stats[1]/4, actual)
                            torch.testing.assert_close(stats[9], (actual_grad*4).square().sum())
                            self.assertTrue((actual_grad[~self.mask] == 0).all())
                            self.assertFalse(stats.requires_grad)
        self.assertIsNone(self.teacher.grad)
        self.assertIsNone(self.features.unembedding.grad)

    def test_interpolation_dense_value_gradient_and_chunks(self):
        for estimator in ("chain", "direct"):
            for interp in (0., .25, .5, .75, 1.):
                for lam in (0., .5):
                    expected = self.reference(self.logits, .3, estimator, 2., -5., lam, interp=interp)
                    expected_grad = torch.autograd.grad(expected, self.logits)[0]
                    for c, v in ((1, 0), (3, 2)):
                        with self.subTest(estimator=estimator, interp=interp, lam=lam, c=c, v=v):
                            actual, stats = self.loss(sigma=.3, estimator=estimator, student_temp=2., amid_lam=lam,
                                                      interp=interp, context_chunk=c, vocab_chunk=v, return_stats=True)
                            grad, = torch.autograd.grad(actual, self.logits)
                            torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-8)
                            torch.testing.assert_close(grad, expected_grad, atol=2e-9, rtol=2e-8)
                            torch.testing.assert_close(stats[1]/4, actual)
                            if estimator == "chain":
                                # loss = discrete KL - interp * posterior KL
                                torch.testing.assert_close(stats[1], stats[3] - interp*stats[4])

    def test_interpolation_endpoints_and_noise(self):
        lp = self.teacher.detach()[self.mask].log_softmax(-1)
        lq = self.logits[self.mask].log_softmax(-1)
        fkl = (lp.exp()*(lp-lq)).sum(-1).mean()
        for estimator in ("chain", "direct"):
            zero, stats = self.loss(sigma=.5, estimator=estimator, interp=0., return_stats=True)
            torch.testing.assert_close(zero, fkl)
            torch.testing.assert_close(stats[5], torch.zeros_like(stats[5]), atol=1e-25, rtol=0)
            # The default is exactly the original GMD objective and gradient.
            default, one = self.loss(estimator=estimator), self.loss(estimator=estimator, interp=1.)
            self.assertTrue(torch.equal(default, one))
            self.assertTrue(torch.equal(torch.autograd.grad(default, self.logits)[0],
                                        torch.autograd.grad(one, self.logits)[0]))
        full = self.loss(sigma=.5, return_stats=True)[1][5]
        half = self.loss(sigma=.5, interp=.5, return_stats=True)[1][5]
        torch.testing.assert_close(half, full/4)

    def test_interpolation_gradcheck(self):
        fn = lambda logits: gmd.dla_gmd(
            logits, self.teacher, self.labels, self.features, sigma=.15, interp=.5,
            num_samples=self.m, fixed_samples=self.samples, student_temp=2., amid_lam=.5, vocab_chunk=3)
        self.assertTrue(torch.autograd.gradcheck(fn, (self.logits,), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_gradient_is_unbiased_against_quadrature_both_directions(self):
        # Enumerate source tokens and Gauss-Hermite nodes, one per context with
        # M=1, so the weighted sum is the exact expectation of the estimator.
        # Compare with autograd through an independent integral of the KL over z.
        centers = torch.tensor([-.9, -.2, .3, 1.1], dtype=torch.double)
        log_p = torch.tensor([.5, .1, .3, .1], dtype=torch.double).log()
        logits = torch.tensor([.2, 1., -.6, .4], dtype=torch.double, requires_grad=True)
        nodes, node_weights = np.polynomial.hermite_e.hermegauss(80)
        nodes = torch.tensor(nodes)
        node_weights = torch.tensor(node_weights / math.sqrt(2*math.pi))
        for sigma in (.25, .6):
            z = torch.linspace(-9., 9., 40001, dtype=torch.double)
            k = -.5*((z[:, None]-centers)/sigma).square() - math.log(sigma*math.sqrt(2*math.pi))
            for reverse in (False, True):
                for interp in (0., .5, 1.):
                    log_r = logits.log_softmax(-1)
                    lP, lQ = (log_p+k).logsumexp(-1), (log_r+k).logsumexp(-1)
                    if reverse:
                        discrete = (log_r.exp()*(log_r-log_p)).sum()
                        smooth = torch.trapezoid(lQ.exp()*(lQ-lP), z)
                    else:
                        discrete = (log_p.exp()*(log_p-log_r)).sum()
                        smooth = torch.trapezoid(lP.exp()*(lP-lQ), z)
                    expected = (1-interp)*discrete + interp*smooth
                    expected_grad, = torch.autograd.grad(expected, logits)
                    source = (log_r if reverse else log_p).exp().detach()
                    x = (centers[:, None] + sigma*nodes).reshape(-1)
                    w = (source[:, None]*node_weights).reshape(-1)
                    kernel = -.5*((x[:, None, None]-centers)/sigma).square()
                    for estimator in ("chain", "direct"):
                        with self.subTest(sigma=sigma, reverse=reverse, interp=interp, estimator=estimator):
                            loss, grad, _ = gmd._estimate(
                                log_p.expand(len(x), -1), log_r.detach().expand(len(x), -1),
                                lambda: iter([(0, kernel)]), estimator, interp, reverse)
                            torch.testing.assert_close((w*loss).sum(), expected.detach(), atol=1e-6, rtol=1e-6)
                            torch.testing.assert_close((w[:, None]*grad).sum(0), expected_grad, atol=1e-6, rtol=1e-6)

    def reverse_reference(self, sigma, estimator, temperature, lam, interp):
        """Dense reverse value, and gradient through an autograd pullback of log r."""
        log_p = self.teacher.detach()[self.mask].log_softmax(-1)
        log_q = (self.logits[self.mask] / temperature).log_softmax(-1)
        log_r = log_q if not lam else (
            (lam*log_p.exp()**3 + (1-lam)*log_q.exp()**3)**(1/3)).log().log_softmax(-1)
        b = self.features.normalized_chunk(0, 4, torch.double).detach()
        b = b - b.mean(1, keepdim=True)
        w = self.features.unembedding.detach()
        scale = (b.square().sum((1, 2)) + 1e-8) * w.square().sum() / w.shape[0]
        phi = (w @ b.transpose(1, 2)) / scale.sqrt()[:, None, None]
        indices, noise = self.samples
        z = phi.gather(1, indices[..., None].expand(-1, -1, phi.shape[-1])) + sigma*noise
        k = -(z[:, :, None, :] - phi[:, None, :, :]).square().sum(-1)/(2*sigma**2)
        lr, r = log_r.detach(), log_r.detach().exp()
        jp, jr = log_p[:, None]+k, lr[:, None]+k
        ratio = jr.logsumexp(-1) - jp.logsumexp(-1)
        rho = jr.softmax(-1)
        log_rho_ratio = jr.log_softmax(-1) - jp.log_softmax(-1)
        post = (rho*log_rho_ratio).sum(-1)
        rkl = (r*(lr-log_p)).sum(-1)
        rkl_grad = r*(lr-log_p-rkl[:, None])
        if estimator == "direct":
            value, grad = ratio.mean(1), ((rho-r[:, None])*ratio[..., None]).mean(1)
        else:
            value = rkl - post.mean(1)
            grad = rkl_grad - (rho*log_rho_ratio - r[:, None]*post[..., None]).mean(1)
        value = ((1-interp)*rkl + interp*value).mean()
        grad = (1-interp)*rkl_grad + interp*grad
        return value, torch.autograd.grad((grad*log_r).sum()/4, self.logits)[0]

    def test_reverse_dense_value_gradient_masks_and_chunks(self):
        for estimator in ("chain", "direct"):
            for interp in (0., .5, 1.):
                for lam in (0., .5):
                    expected, expected_grad = self.reverse_reference(.3, estimator, 2., lam, interp)
                    for c, v in ((1, 0), (3, 2), (20, 20)):
                        with self.subTest(estimator=estimator, interp=interp, lam=lam, c=c, v=v):
                            actual, stats = self.loss(sigma=.3, estimator=estimator, student_temp=2., amid_lam=lam,
                                                      interp=interp, reverse_weight=1., context_chunk=c,
                                                      vocab_chunk=v, return_stats=True)
                            grad, = torch.autograd.grad(actual, self.logits)
                            torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-8)
                            torch.testing.assert_close(grad, expected_grad, atol=2e-9, rtol=2e-8)
                            self.assertTrue((grad[~self.mask] == 0).all())
                            torch.testing.assert_close(stats[1]/4, actual)
                            torch.testing.assert_close(stats[9], (grad*4).square().sum())
        self.assertIsNone(self.teacher.grad)

    def test_direction_weight_endpoints_and_mixture(self):
        for estimator in ("chain", "direct"):
            def run(**kwargs):
                loss, stats = self.loss(sigma=.3, estimator=estimator, student_temp=2., amid_lam=.5,
                                        return_stats=True, **kwargs)
                return loss, torch.autograd.grad(loss, self.logits)[0], stats
            default, forward, reverse = run(), run(reverse_weight=0.), run(reverse_weight=1.)
            self.assertTrue(torch.equal(default[0], forward[0]) and torch.equal(default[1], forward[1]))
            self.assertGreater((forward[1]-reverse[1]).abs().max().item(), 1e-4)
            for vocab_chunk in (0, 3):
                mixed = run(reverse_weight=.25, vocab_chunk=vocab_chunk)
                torch.testing.assert_close(mixed[0], .75*forward[0] + .25*reverse[0])
                torch.testing.assert_close(mixed[1], .75*forward[1] + .25*reverse[1])
                torch.testing.assert_close(mixed[2][1:5], .75*forward[2][1:5] + .25*reverse[2][1:5])
                torch.testing.assert_close(mixed[2][5:7], .75**2*forward[2][5:7] + .25**2*reverse[2][5:7])

    def test_reverse_limits_zero_and_sampling_noise(self):
        lp = self.teacher.detach()[self.mask].log_softmax(-1)
        lq = self.logits[self.mask].log_softmax(-1)
        rkl = (lq.exp()*(lq-lp)).sum(-1).mean()
        rkl_grad, = torch.autograd.grad(rkl, self.logits)
        # sigma -> 0 and interp = 0 are both the discrete reverse KL.
        for kwargs in ({"sigma": 1e-5}, {"sigma": .5, "interp": 0.}):
            # The small-sigma samples must come from the student mixture.
            loss = gmd.dla_gmd(self.logits, self.teacher, self.labels, self.features, num_samples=8,
                               reverse_weight=1., generator=torch.Generator().manual_seed(3), **kwargs)
            torch.testing.assert_close(loss, rkl)
            torch.testing.assert_close(torch.autograd.grad(loss, self.logits)[0], rkl_grad)
        # Value and stochastic gradient vanish at p = r, for every sample.
        self.logits = (self.teacher.detach()*2).requires_grad_()
        for weight in (.5, 1.):
            for lam in (0., .5):
                loss = self.loss(student_temp=2., amid_lam=lam, reverse_weight=weight)
                torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-13, rtol=0)
                grad, = torch.autograd.grad(loss, self.logits)
                torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-13, rtol=0)
        # The chain form has much less gradient noise at small sigma.
        p = torch.tensor([.5, .3, .2], dtype=torch.double).expand(512, -1)
        r = torch.tensor([.2, .3, .5], dtype=torch.double).expand_as(p)
        centers, gen = torch.tensor([0., 1., 2.], dtype=torch.double), torch.Generator().manual_seed(42)
        v = torch.multinomial(r, 4, replacement=True, generator=gen)
        z = centers[v] + .05*torch.randn(v.shape, dtype=torch.double, generator=gen)
        k = -.5*((z[..., None]-centers)/.05).square()
        noise = [gmd._estimate(p.log(), r.log(), lambda: iter([(0, k)]), e, 1., True)[1].var(0).sum()
                 for e in ("chain", "direct")]
        self.assertLess(noise[0], noise[1]*.01)

    def test_reverse_support_mismatch_adaptive_and_mixed_precision(self):
        # Student mass where the teacher has none: discrete reverse KL is infinite.
        teacher = self.teacher.detach().clone()
        teacher[..., 0] = -torch.inf
        for estimator in ("chain", "direct"):
            values = []
            for interp in (.5, 1.):
                loss, stats = gmd.dla_gmd(self.logits, teacher, self.labels, self.features, sigma=.3,
                                          num_samples=self.m, fixed_samples=self.samples, estimator=estimator,
                                          interp=interp, reverse_weight=1., return_stats=True)
                self.assertEqual(stats[8].item(), 4)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(torch.autograd.grad(loss, self.logits)[0]).all())
                values.append(loss)
            torch.testing.assert_close(values[0], values[1])
        full = self.loss(adaptive_scale=.5, reverse_weight=.5, student_temp=2., amid_lam=.5)
        chunked = self.loss(adaptive_scale=.5, reverse_weight=.5, student_temp=2., amid_lam=.5,
                            context_chunk=3, vocab_chunk=2)
        torch.testing.assert_close(full, chunked)
        self.logits = self.logits.detach().to(torch.bfloat16).requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = self.loss(reverse_weight=1., student_temp=2., amid_lam=.5)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.isfinite(self.logits.grad).all())

    def test_fine_weight_dense_value_and_gradient(self):
        for estimator in ("chain", "direct"):
            for c in (.5, 2.):
                for lam in (0., .5):
                    expected = self.reference(self.logits, .3, estimator, 2., lam=lam, interp=-c)
                    expected_grad, = torch.autograd.grad(expected, self.logits)
                    for chunk, vocab in ((1, 0), (3, 2)):
                        with self.subTest(estimator=estimator, c=c, lam=lam, chunk=chunk):
                            actual, stats = self.loss(sigma=.3, estimator=estimator, student_temp=2., amid_lam=lam,
                                                      fine_weight=c, context_chunk=chunk, vocab_chunk=vocab,
                                                      return_stats=True)
                            grad, = torch.autograd.grad(actual, self.logits)
                            torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-8)
                            torch.testing.assert_close(grad, expected_grad, atol=2e-9, rtol=2e-8)
                            if estimator == "chain":
                                # Logged terms: loss = KL + c * posterior KL.
                                torch.testing.assert_close(stats[1], stats[3] + c*stats[4])

    def test_fine_weight_default_bounds_and_optimum(self):
        for adaptive in (None, .5):
            opts = dict(sigma=.3, student_temp=2., amid_lam=.5, adaptive_scale=adaptive)
            self.assertTrue(torch.equal(self.loss(**opts), self.loss(fine_weight=0., **opts)))
            kl, gmd_loss = self.loss(interp=0., **opts), self.loss(**opts)
            for c in (.5, 1., 3.):
                value = self.loss(fine_weight=c, **opts)
                # coarse + (1+c) * fine on the same samples
                torch.testing.assert_close(value, gmd_loss + (1+c)*(kl-gmd_loss))
                self.assertGreater(value.item(), kl.item())
        # On average over z the fine term is at most KL, hence L_c <= (1+c) * KL.
        with torch.no_grad():
            opts = dict(sigma=.3, num_samples=4096, generator=torch.Generator().manual_seed(5))
            value = gmd.dla_gmd(self.logits, self.teacher, self.labels, self.features, fine_weight=1., **opts)
            self.assertLess(value.item(), 2*self.loss(interp=0.).item())
        self.logits = (self.teacher.detach()*2).requires_grad_()
        for lam in (0., .5):
            value = self.loss(sigma=.3, student_temp=2., amid_lam=lam, fine_weight=1.)
            torch.testing.assert_close(value, torch.zeros_like(value), atol=1e-13, rtol=0)
            grad, = torch.autograd.grad(value, self.logits)
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-13, rtol=0)

    def test_fine_weight_penalizes_near_tokens_more(self):
        # Tokens A and B share a signature, C is far. Both students have the same KL.
        p = torch.tensor([[.8, .1, .1]], dtype=torch.double)
        centers, gen = torch.tensor([0., .6, 4.], dtype=torch.double), torch.Generator().manual_seed(0)
        v = torch.multinomial(p, 4096, replacement=True, generator=gen)
        z = centers[v] + .5*torch.randn(v.shape, dtype=torch.double, generator=gen)
        k = -.5*((z[..., None]-centers)/.5).square()
        def value(r, interp):
            r = torch.tensor([r], dtype=torch.double)
            return gmd._estimate(p.log(), r.log(), lambda: iter([(0, k)]), "chain", interp)[0].item()
        near, far = [.6, .3, .1], [.6, .1, .3]
        self.assertAlmostEqual(value(near, 0.), value(far, 0.))
        self.assertLess(value(near, 1.), value(far, 1.))       # GMD tolerates the near token
        self.assertGreater(value(near, -1.), value(far, -1.))  # the fine term does the opposite

    def dense_phi(self):
        b = self.features.normalized_chunk(0, 4, torch.double).detach()
        centered = b - b.mean(1, keepdim=True)
        w = self.features.unembedding.detach()
        scale = (centered.square().sum((1, 2)) + 1e-8) * w.square().sum() / w.shape[0]
        return (w @ centered.transpose(1, 2)) / scale.sqrt()[:, None, None]

    def dense_omega(self, mode, noise, sigma, kl):
        """Direct-distance reference for omega; sigma is a float or one value per context."""
        log_p = self.teacher.detach()[self.mask].log_softmax(-1)
        log_q = self.logits.detach()[self.mask].log_softmax(-1)  # temperature 1, no assistant
        y = self.labels[self.mask]
        if mode == "kl":
            return 1 - torch.exp(-kl)
        if mode == "token":
            return 1 - (log_p - log_q).exp()[torch.arange(4), y].clamp(max=1)
        phi = self.dense_phi()
        sigma = torch.as_tensor(sigma, dtype=torch.double).expand(4)[:, None, None]
        z = phi[torch.arange(4), y][:, None] + sigma*noise
        k = -(z[:, :, None] - phi[:, None]).square().sum(-1) / (2*sigma**2)
        ratio = ((log_p[:, None] + k).logsumexp(-1) - (log_q[:, None] + k).logsumexp(-1)).exp()
        return 1 - ratio.clamp(max=1).mean(-1)

    def test_kl_weight_dense_value_gradient_stats_and_chunks(self):
        noise, gamma, ratio = torch.randn(4, 6, 5, dtype=torch.double), 1.7, 2.
        log_p = self.teacher.detach()[self.mask].log_softmax(-1)
        for mode in ("geo", "token", "kl"):
            for lam in (0., .5):
                for adaptive in (None, .5):
                    log_q = (self.logits[self.mask] / 2.).log_softmax(-1)
                    r = ((1-lam)*log_q.exp()**3 + lam*log_p.exp()**3) ** (1/3)
                    kl = (log_p.exp() * (log_p - (r / r.sum(-1, keepdim=True)).log())).sum(-1)
                    sigma = .3 if adaptive is None else torch.stack([torch.pdist(x).median()*.5 for x in self.dense_phi()])
                    omega = self.dense_omega(mode, noise, sigma*ratio, kl.detach())
                    expected = ((1 + gamma*omega) * kl).mean()  # omega carries no gradient
                    expected_grad, = torch.autograd.grad(expected, self.logits)
                    for chunk, vocab in ((1, 0), (3, 2), (20, 20)):
                        with self.subTest(mode=mode, lam=lam, adaptive=adaptive, chunk=chunk, vocab=vocab):
                            actual, stats, weights = self.loss(
                                sigma=.3, student_temp=2., amid_lam=lam, interp=0., adaptive_scale=adaptive,
                                context_chunk=chunk, vocab_chunk=vocab, return_stats=True, return_weight_stats=True,
                                kl_weight=gmd.KLWeight(mode, gamma, ratio, 6, noise=noise))
                            grad, = torch.autograd.grad(actual, self.logits)
                            torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-8)
                            torch.testing.assert_close(grad, expected_grad, atol=2e-9, rtol=2e-8)
                            torch.testing.assert_close(stats[1]/4, actual)
                            torch.testing.assert_close(stats[3]/4, kl.mean())  # logged KL is unweighted
                            torch.testing.assert_close(stats[9], (grad*4).square().sum())
                            k = kl.detach()
                            torch.testing.assert_close(weights, torch.stack([
                                torch.tensor(4., dtype=torch.double), omega.sum(), omega.square().sum(), k.sum(),
                                k.square().sum(), (omega*k).sum(), (omega > .5).double().sum()]))
                            self.assertFalse(weights.requires_grad)

    def test_kl_weight_zero_gamma_is_exactly_plain_kl(self):
        def run(kl_weight):
            loss, stats = gmd.dla_gmd(self.logits, self.teacher, self.labels, self.features, sigma=.3, num_samples=8,
                                      student_temp=2., amid_lam=.5, interp=0., return_stats=True, kl_weight=kl_weight,
                                      generator=torch.Generator().manual_seed(3))
            return loss, stats, torch.autograd.grad(loss, self.logits)[0]
        plain = run(None)
        for mode in ("none", "geo", "token", "kl"):
            weight = lambda gamma: gmd.KLWeight(mode, gamma, generator=torch.Generator().manual_seed(4))
            with self.subTest(mode=mode):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(plain, run(weight(0.)))))
                if mode != "none":
                    loss, stats, _ = run(weight(2.))
                    self.assertGreater(loss.item(), plain[0].item())
                    self.assertLess(loss.item(), 3*plain[0].item())
                    # Same samples and unweighted diagnostics: only the objective and gradient change.
                    self.assertTrue(torch.equal(stats[2:5], plain[1][2:5]))
        state = gmd.GMDState(seed=5)
        first = torch.rand(3, generator=state.rng(torch.device("cpu")))
        other = gmd.GMDState(seed=5)
        weight_draw = torch.rand(3, generator=other.weight_rng(torch.device("cpu")))
        self.assertTrue(torch.equal(first, torch.rand(3, generator=other.rng(torch.device("cpu")))))
        self.assertFalse(torch.equal(first, weight_draw))

    def test_kl_weight_limits_and_optimum(self):
        noise = torch.randn(4, 6, 5, dtype=torch.double)
        def omega_sum(mode, ratio=1., sigma=.3):
            weight = gmd.KLWeight(mode, 1., ratio, 6, noise=noise)
            return self.loss(sigma=sigma, interp=0., kl_weight=weight, return_weight_stats=True)[1][1]
        # A vanishing kernel sees only the token itself; a huge one sees no difference.
        torch.testing.assert_close(omega_sum("geo", sigma=1e-5), omega_sum("token"), atol=1e-8, rtol=1e-8)
        self.assertGreater(omega_sum("token").item(), 0.)
        self.assertLess(omega_sum("geo", ratio=1e4).item(), 1e-3)
        self.logits = self.teacher.detach().clone().requires_grad_()
        for mode in ("geo", "token", "kl"):
            loss, weights = self.loss(interp=0., kl_weight=gmd.KLWeight(mode, 2., 1., 6, noise=noise),
                                      return_weight_stats=True)
            torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-13, rtol=0)
            torch.testing.assert_close(weights[1], torch.zeros_like(loss), atol=1e-12, rtol=0)
            grad, = torch.autograd.grad(loss, self.logits)
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-13, rtol=0)

    def test_geo_rejection_forgives_near_tokens_and_averages_to_total_variation(self):
        # One-dimensional signatures: tokens 0 and 1 are close, token 2 is far.
        weight, a = torch.tensor([[0.], [.1], [4.]], dtype=torch.double), torch.ones(3, 1, 1, dtype=torch.double)
        log_p = torch.tensor([[.85, .05, .1]], dtype=torch.double).log().expand(3, -1)
        log_q = torch.tensor([[.05, .55, .4]], dtype=torch.double).log().expand(3, -1)
        noise = torch.randn(3, 40000, 1, dtype=torch.double, generator=torch.Generator().manual_seed(0))
        omega = gmd._smoothed_rejection(log_p, log_q, torch.arange(3), noise, a, weight, None, 2, .3)
        token = 1 - (log_p - log_q).exp()[0].clamp(max=1)
        self.assertGreater(token[1].item(), .9)   # the teacher rejects token 1 itself...
        self.assertLess(omega[1].item(), .1)      # ...but supports its neighbour
        self.assertAlmostEqual(omega[2].item(), token[2].item(), places=2)  # an isolated token is unchanged
        # Averaged over tokens drawn from the student, omega is the total variation of P and Q.
        x = torch.linspace(-3., 7., 20001, dtype=torch.double)
        density = lambda log_w: (log_w[0].exp() * torch.exp(-.5*((x[:, None]-weight[:, 0])/.3)**2)).sum(-1) / (.3*math.sqrt(2*math.pi))
        tv = .5 * torch.trapezoid((density(log_p) - density(log_q)).abs(), x)
        self.assertAlmostEqual((log_q[0].exp()*omega).sum().item(), tv.item(), places=2)

    def test_gradcheck_with_fixed_samples(self):
        fn = lambda logits: gmd.dla_gmd(
            logits, self.teacher, self.labels, self.features, sigma=.15,
            num_samples=self.m, fixed_samples=self.samples, student_temp=2.,
            amid_lam=.5, vocab_chunk=3,
        )
        self.assertTrue(torch.autograd.gradcheck(fn, (self.logits,), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_adaptive_bandwidth_dense_value_gradient_and_chunks(self):
        # Independent dense geometry and per-context pairwise medians.
        b = self.features.normalized_chunk(0, 4, torch.double).detach()
        centered = b - b.mean(1, keepdim=True)
        w = self.features.unembedding.detach()
        scale = (centered.square().sum((1, 2)) + 1e-8) * w.square().sum() / w.shape[0]
        phi = (w @ centered.transpose(1, 2)) / scale.sqrt()[:, None, None]
        expected_sigma = torch.stack([torch.pdist(row).median() * .5 for row in phi])
        self.assertGreater(expected_sigma.std().item(), 0.)
        for estimator in ("chain", "direct"):
            expected = self.reference(self.logits, expected_sigma, estimator, 2., -5., .5)
            expected_grad = torch.autograd.grad(expected, self.logits)[0]
            for c, v in ((1, 0), (3, 2), (20, 20)):
                with self.subTest(estimator=estimator, c=c, v=v):
                    actual, stats, sigmas, fallbacks = self.loss(
                        adaptive_scale=.5, estimator=estimator, student_temp=2., amid_lam=.5,
                        context_chunk=c, vocab_chunk=v, return_bandwidth_stats=True)
                    torch.testing.assert_close(sigmas, expected_sigma)
                    self.assertEqual(fallbacks.item(), 0)
                    torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-8)
                    torch.testing.assert_close(torch.autograd.grad(actual, self.logits)[0], expected_grad,
                                               atol=2e-9, rtol=2e-8)
                    self.assertEqual(stats[0].item(), 4)
                    self.assertFalse(sigmas.requires_grad)
        self.assertIsNone(self.teacher.grad)
        self.assertIsNone(self.features.unembedding.grad)

    def test_adaptive_sigma_teacher_top_eight_positive_pairs_and_fallback(self):
        a = torch.tensor([[[1.]], [[0.]]], dtype=torch.double)
        # Last two entries are far away but not in the teacher top-8.
        w = torch.tensor([[0.], [0.], [1.], [2.], [3.], [4.], [5.], [6.], [100.], [200.]],
                         dtype=torch.double)
        p = torch.arange(10., 0., -1., dtype=torch.double).expand(2, -1)
        sigmas, fallback = gmd._adaptive_sigma(a, w, p, .5, .123)
        distances = torch.pdist(w[:8])
        expected = distances[distances > 0].median() * .5
        torch.testing.assert_close(sigmas, torch.tensor([expected.item(), .123], dtype=torch.double))
        self.assertEqual(fallback.tolist(), [False, True])

    def test_adaptive_degenerate_empty_and_invalid_mode(self):
        f = self.features
        degenerate = dla.DLAFeatures(tuple(torch.zeros_like(x) for x in f.components),
                                     f.final_residual, f.norm_weight, f.norm_eps, f.layer_norm, f.unembedding)
        loss, _, sigmas, fallbacks = gmd.dla_gmd(
            self.logits, self.teacher, self.labels, degenerate, sigma=.123, adaptive_scale=.5,
            num_samples=self.m, fixed_samples=self.samples, return_bandwidth_stats=True)
        torch.testing.assert_close(sigmas, torch.full_like(sigmas, .123))
        self.assertEqual(fallbacks.item(), 4)
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-13, rtol=0)
        empty = torch.full_like(self.labels, -100)
        features = dla.DLAFeatures(tuple(x[:0] for x in f.components), f.final_residual[:0],
                                   f.norm_weight, f.norm_eps, f.layer_norm, f.unembedding)
        loss, stats, sigmas, fallbacks = gmd.dla_gmd(
            self.logits, self.teacher, empty, features, sigma=.1, adaptive_scale=.5,
            return_bandwidth_stats=True)
        self.assertEqual(sigmas.numel(), 0)
        self.assertEqual(fallbacks.item(), 0)
        self.assertEqual(stats[0].item(), 0)
        self.assertEqual(loss.item(), 0)
        torch.testing.assert_close(torch.autograd.grad(loss, self.logits)[0], torch.zeros_like(self.logits))
        with self.assertRaises(ValueError):
            gmd.GMDState(.1, bandwidth="adaptive")
        with self.assertRaises(ValueError):
            self.loss(adaptive_scale=0.)

    def test_chain_zero_at_equal_distributions(self):
        self.logits = (self.teacher.detach()*2).requires_grad_()
        for lam in (0., .5, 1.):
            loss = self.loss(student_temp=2., amid_lam=lam)
            torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-13, rtol=0)
            grad, = torch.autograd.grad(loss, self.logits)
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-13, rtol=0)

    def test_small_sigma_chain_matches_discrete_fkl(self):
        actual = self.loss(sigma=1e-5)
        lp = self.teacher.detach()[self.mask].log_softmax(-1)
        lq = self.logits[self.mask].log_softmax(-1)
        expected = (lp.exp()*(lp-lq)).sum(-1).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, self.logits)[0],
                                   torch.autograd.grad(expected, self.logits)[0])

    def test_one_hot_disjoint_support_uses_direct_estimator(self):
        # The antithetic samples integrate the Gaussian KL's linear noise term exactly.
        teacher = torch.full_like(self.teacher, -torch.inf).detach()
        student = torch.full_like(self.logits, -torch.inf).detach()
        teacher[..., 0] = 0
        student[..., 1] = 0
        student.requires_grad_()
        indices = torch.zeros(4, self.m, dtype=torch.long)
        noise_half = self.samples[1][:, :self.m//2]
        noise = torch.cat((noise_half, -noise_half), dim=1)
        sigma = .1
        a = self.features.normalized_chunk(0, 4, torch.double).detach()
        a = a-a.mean(1, keepdim=True)
        w = self.features.unembedding.detach()
        scale = (a.square().sum((1,2))+1e-8)*w.square().sum()/w.shape[0]
        delta = ((w[0]-w[1]) @ a.transpose(1,2))/scale.sqrt()[:, None]
        expected = delta.square().sum(-1).mean()/(2*sigma**2)
        actual, stats = gmd.dla_gmd(student, teacher, self.labels, self.features,
                                  sigma=sigma, fixed_samples=(indices, noise), num_samples=self.m,
                                  return_stats=True, vocab_chunk=3)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(stats[8].item(), 4)
        grad, = torch.autograd.grad(actual, student)
        self.assertTrue(torch.isfinite(grad).all())
        # The discrete KL is infinite here, so interpolation keeps pure GMD.
        for estimator in ("chain", "direct"):
            mixed = gmd.dla_gmd(student, teacher, self.labels, self.features, sigma=sigma, interp=.5,
                                fixed_samples=(indices, noise), num_samples=self.m, estimator=estimator)
            torch.testing.assert_close(mixed, expected)
            torch.testing.assert_close(torch.autograd.grad(mixed, student)[0], grad)

    def test_empty_and_zero_geometry(self):
        empty = torch.full_like(self.labels, -100)
        f = self.features
        features = dla.DLAFeatures(tuple(x[:0] for x in f.components), f.final_residual[:0],
                                   f.norm_weight, f.norm_eps, f.layer_norm, f.unembedding)
        loss, stats = gmd.dla_gmd(self.logits, self.teacher, empty, features, sigma=.1, return_stats=True)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(stats.sum().item(), 0.)
        self.assertTrue((torch.autograd.grad(loss, self.logits)[0] == 0).all())
        degenerate = dla.DLAFeatures(tuple(torch.zeros_like(x) for x in f.components),
                                     f.final_residual, f.norm_weight, f.norm_eps, f.layer_norm, f.unembedding)
        loss = gmd.dla_gmd(self.logits, self.teacher, self.labels, degenerate, sigma=.1,
                           num_samples=self.m, fixed_samples=self.samples)
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-13, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(loss, self.logits)[0], torch.zeros_like(self.logits),
                                   atol=1e-13, rtol=0)

    def test_mixed_precision_finite_and_teacher_detached(self):
        self.logits = self.logits.detach().to(torch.bfloat16).requires_grad_()
        self.teacher = self.teacher.detach().to(torch.bfloat16).requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = self.loss(estimator="chain", vocab_chunk=2, student_temp=2., amid_lam=.5)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(self.logits.grad).all())
        self.assertIsNone(self.teacher.grad)
        self.assertTrue(all(x.grad is None for x in self.features.components))

    def test_calibration_fixed_and_dedicated_rng(self):
        state = gmd.GMDState(sigma_scale=.25, seed=7)
        sigma = state.resolve(self.teacher, self.labels, self.features, 1e-8)
        self.assertGreater(sigma, 0.)
        self.assertEqual(state.source, "calibrated")
        self.assertAlmostEqual(sigma, state.median_distance*.25)
        self.assertEqual(state.resolve(self.teacher*0, self.labels, self.features, 1e-8), sigma)
        before = torch.random.get_rng_state().clone()
        gen = state.rng(self.logits.device)
        self.assertIs(gen, state.rng(self.logits.device))
        loss = gmd.dla_gmd(self.logits, self.teacher, self.labels, self.features,
                           sigma=sigma, generator=gen)
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(torch.random.get_rng_state(), before)
        fixed = gmd.GMDState(.2)
        self.assertEqual(fixed.resolve(None, None, None, 1e-8), .2)

    def test_mixture_geometry_and_large_bandwidth_limit(self):
        # Numeric quadrature in one dimension independently verifies nonnegativity,
        # matching more than the first moment, geometry-awareness, and the limit.
        def mixture_kl(p, q, centers, sigma):
            bound = centers.abs().max().item() + 12*sigma
            z = torch.linspace(-bound, bound, 24001, dtype=torch.double)
            k = -.5*((z[:, None]-centers)/sigma).square() - math.log(sigma*math.sqrt(2*math.pi))
            lp, lq = (p.log() + k).logsumexp(-1), (q.log() + k).logsumexp(-1)
            return torch.trapezoid(lp.exp()*(lp-lq), z)
        centers = torch.tensor([-1., 0., 1.], dtype=torch.double)
        p = torch.tensor([.5, 0., .5], dtype=torch.double)
        q = torch.tensor([0., 1., 0.], dtype=torch.double)
        self.assertEqual((p*centers).sum().item(), (q*centers).sum().item())
        self.assertGreater(mixture_kl(p, q, centers, .3).item(), .1)
        p = torch.tensor([1., 0., 0.], dtype=torch.double)
        self.assertLess(mixture_kl(p, q, centers, .5), mixture_kl(p, torch.tensor([0., 0., 1.], dtype=torch.double), centers, .5))
        p = torch.tensor([.6, .3, .1], dtype=torch.double)
        q = torch.tensor([.2, .3, .5], dtype=torch.double)
        target = ((p-q)*centers).sum().square()
        sigma = 20.
        torch.testing.assert_close(2*sigma**2*mixture_kl(p, q, centers, sigma), target, atol=1e-4, rtol=2e-3)
        discrete = (p*(p.log()-q.log())).sum()
        smoothed = [mixture_kl(p, q, centers, width) for width in (.05, .2, 1., 20.)]
        torch.testing.assert_close(smoothed[0], discrete, atol=1e-8, rtol=1e-8)
        self.assertTrue(all(a >= b >= 0 for a, b in zip(smoothed, smoothed[1:])))

    def test_chain_estimator_reduces_small_sigma_sampling_noise(self):
        p = torch.tensor([.5, .3, .2], dtype=torch.double).expand(512, -1)
        q = torch.tensor([.2, .3, .5], dtype=torch.double).expand_as(p)
        centers = torch.tensor([0., 1., 2.], dtype=torch.double)
        sigma = .05
        def estimate(m, method):
            gen = torch.Generator().manual_seed(42)
            v = torch.multinomial(p, m, replacement=True, generator=gen)
            z = centers[v] + sigma*torch.randn(v.shape, dtype=torch.double, generator=gen)
            k = -.5*((z[..., None]-centers)/sigma).square()
            loss, grad, _ = gmd._estimate(p.log(), q.log(), lambda: iter([(0, k)]), method)
            return loss.var().item(), grad.var(0).sum().item()
        direct4, direct_grad4 = estimate(4, "direct")
        direct16, direct_grad16 = estimate(16, "direct")
        chain4, chain_grad4 = estimate(4, "chain")
        self.assertLess(direct16, direct4)
        self.assertLess(direct_grad16, direct_grad4)
        self.assertLess(chain4, direct4*0.01)
        self.assertLess(chain_grad4, direct_grad4*0.01)

    def test_tiny_gpt2_teacher_student_training_step(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        teacher = GPT2LMHeadModel(GPT2Config(vocab_size=23, n_embd=16, n_layer=2,
                                            n_head=2, n_positions=16, bos_token_id=0, eos_token_id=1))
        student = GPT2LMHeadModel(GPT2Config(vocab_size=23, n_embd=8, n_layer=1,
                                            n_head=2, n_positions=16, bos_token_id=0, eos_token_id=1))
        inputs = {"input_ids": torch.randint(0, 23, (2, 5))}
        labels = inputs["input_ids"].clone()
        labels[:, :2] = -100
        teacher_logits, features = dla.teacher_forward_with_dla(teacher, inputs, labels)
        state = gmd.GMDState(seed=42)
        sigma = state.resolve(teacher_logits, labels, features, 1e-8)
        optimizer = torch.optim.SGD(student.parameters(), lr=.01)
        before = student.get_output_embeddings().weight.detach().clone()
        loss = gmd.dla_gmd(student(**inputs, use_cache=False).logits, teacher_logits, labels,
                           features, sigma=sigma, context_chunk=2, student_temp=2.,
                           amid_lam=.5, generator=state.rng(teacher_logits.device))
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(param.grad is None for param in teacher.parameters()))
        self.assertFalse(torch.equal(before, student.get_output_embeddings().weight))
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in teacher.modules()))

    def test_calibration_pools_other_ranks_with_empty_local_batch(self):
        from unittest.mock import patch
        labels = torch.full_like(self.labels, -100)
        f = self.features
        features = dla.DLAFeatures(tuple(x[:0] for x in f.components), f.final_residual[:0],
                                   f.norm_weight, f.norm_eps, f.layer_norm, f.unembedding)
        state = gmd.GMDState(sigma_scale=.25)
        def fake_all_gather(gathered, local):
            gathered[0].copy_(local)
            gathered[1].copy_(local)
            gathered[1][:3] = torch.tensor([.2, .4, .6])
        with patch.object(gmd.dist, "is_initialized", return_value=True), \
                patch.object(gmd.dist, "get_world_size", return_value=2), \
                patch.object(gmd.dist, "all_gather", side_effect=fake_all_gather):
            sigma = state.resolve(self.teacher, labels, features, 1e-8)
        self.assertAlmostEqual(sigma, .1, places=6)
        self.assertEqual(state.source, "calibrated")

    def test_invalid_parameters(self):
        for kwargs in ({"sigma": 0.}, {"num_samples": 0}, {"student_temp": 0.},
                       {"context_chunk": 0}, {"vocab_chunk": -1}, {"estimator": "bad"},
                       {"amid_lam": 1.1}, {"interp": -.1}, {"interp": 1.1}, {"interp": float("nan")},
                       {"reverse_weight": -.1}, {"reverse_weight": 1.1}, {"reverse_weight": float("nan")},
                       {"fine_weight": -.1}, {"fine_weight": float("nan")}, {"fine_weight": float("inf")},
                       {"fine_weight": 1., "interp": .5}, {"fine_weight": 1., "interp": 0.},
                       {"fine_weight": 1., "reverse_weight": .5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.loss(**kwargs)
        for weight, kwargs in ((("geo", 2.), {}), (("geo", 2.), {"interp": .5}), (("kl", 2.), {"interp": 0., "reverse_weight": 1.}),
                               (("size", 2.), {"interp": 0.}), (("geo", -1.), {"interp": 0.}),
                               (("token", float("nan")), {"interp": 0.}), (("geo", 2., 0.), {"interp": 0.}),
                               (("geo", 2., 1., 0), {"interp": 0.})):
            with self.subTest(weight=weight, kwargs=kwargs), self.assertRaises(ValueError):
                self.loss(kl_weight=gmd.KLWeight(*weight), **kwargs)
        with self.assertRaises(ValueError):
            self.loss(interp=0., kl_weight=gmd.KLWeight("geo", 1., 1., 6, noise=torch.zeros(4, 5, 5)))

    def test_kl_weight_empty_batch(self):
        f = self.features
        empty = dla.DLAFeatures(tuple(c[:0] for c in f.components), f.final_residual[:0],
                                f.norm_weight, f.norm_eps, f.layer_norm, f.unembedding)
        loss, weights = gmd.dla_gmd(self.logits, self.teacher, torch.full_like(self.labels, -100), empty, sigma=.3,
                                    interp=0., kl_weight=gmd.KLWeight("geo", 2.), return_weight_stats=True)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(weights.tolist(), [0.]*7)
        loss.backward()
        self.assertTrue((self.logits.grad == 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
