"""CPU checks for standalone and AMiD DLA-KD: python tools/test_dlakd.py."""

import importlib.util
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

# Load the isolated loss without importing the CUDA/DeepSpeed training stack.
spec = importlib.util.spec_from_file_location("dlakd_under_test", Path(__file__).resolve().parents[1] / "distillm" / "dlakd.py")
dla = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dla
spec.loader.exec_module(dla)


class DLAKDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.labels = torch.tensor([[1, -100, 3], [0, 2, -100]])
        self.mask = self.labels.ne(-100)
        self.student = torch.randn(2, 3, 7, dtype=torch.double, requires_grad=True)
        self.teacher = torch.randn(2, 3, 7, dtype=torch.double, requires_grad=True)
        components = tuple(torch.randn(4, 5, dtype=torch.double) for _ in range(5))
        self.features = dla.DLAFeatures(
            components, torch.stack(components).sum(dim=0), torch.rand(5, dtype=torch.double),
            1e-5, True, torch.randn(7, 5, dtype=torch.double),
        )

    def dense_reference(self, logits, beta, temperature, alpha=-5., lam=0.):
        log_p = self.teacher.detach()[self.mask].log_softmax(-1)
        log_q = (logits[self.mask] / temperature).log_softmax(-1)
        p, q = log_p.exp(), log_q.exp()
        # Independent dense probability-space reference for AMiD.
        if lam == 0.:
            r, log_r = q, log_q
        elif lam == 1.:
            r, log_r = p, log_p
        elif alpha >= 1.:
            log_r = (lam * log_p + (1. - lam) * log_q).log_softmax(-1)
            r = log_r.exp()
        else:
            power = (1. - alpha) / 2.
            r = (lam * p.pow(power) + (1. - lam) * q.pow(power)).pow(1. / power)
            r = r / r.sum(-1, keepdim=True)
            log_r = r.log()
        fkl = (p * (log_p - log_r)).sum(-1).mean()
        b_t = self.features.normalized_chunk(0, len(p), torch.double)
        # Explicit vocabulary signatures and pairwise squared distances.
        phi = self.features.unembedding @ b_t.transpose(1, 2)
        phi = phi - phi.mean(-1, keepdim=True)
        cost = (phi[:, :, None, :] - phi[:, None, :, :]).square().sum(-1)
        delta = p - r
        numerator = -0.5 * torch.einsum("ni,nij,nj->n", delta, cost, delta)
        centered = b_t - b_t.mean(1, keepdim=True)
        scale = (centered.square().sum((1, 2)) + 1e-8) * self.features.unembedding.square().sum() / p.shape[-1]
        geo = (numerator / scale).mean()
        return fkl + beta * geo, fkl, geo

    def test_dense_value_and_student_gradient(self):
        for beta, temp in [(1., 1.), (10., 2.)]:
            expected, fkl, geo = self.dense_reference(self.student, beta, temp)
            expected_grad = torch.autograd.grad(expected, self.student)[0]
            for chunk in [1, 3, 100]:
                actual, actual_fkl, actual_geo = dla.dlakd(
                    self.student, self.teacher, self.labels, self.features,
                    beta=beta, chunk_size=chunk, student_temp=temp, return_components=True,
                )
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(actual_fkl, fkl)
                torch.testing.assert_close(actual_geo, geo)
                actual_grad = torch.autograd.grad(actual, self.student)[0]
                torch.testing.assert_close(actual_grad, expected_grad)
                self.assertTrue((actual_grad[~self.mask] == 0).all())
            self.assertIsNone(self.teacher.grad)

    def test_beta_zero_is_fkl_without_features(self):
        actual = dla.dlakd(self.student, self.teacher, self.labels, beta=0., chunk_size=2)
        expected = F.kl_div(self.student[self.mask].log_softmax(-1), self.teacher.detach()[self.mask].softmax(-1), reduction="batchmean")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, self.student)[0], torch.autograd.grad(expected, self.student)[0])

    def test_amid_loss_gradient_and_diagnostics(self):
        n = int(self.mask.sum())
        # WASD's defaults, arithmetic/geometric branches and asymmetric mixtures.
        for alpha, lam in [(-5., .5), (-1., .2), (.5, .8), (1., .5), (2., .3)]:
            for beta, temp in [(1., 1.), (2000., 2.)]:
                with self.subTest(alpha=alpha, lam=lam, beta=beta, temp=temp):
                    expected, fkl, geo = self.dense_reference(self.student, beta, temp, alpha, lam)
                    g_fkl = torch.autograd.grad(fkl, self.student, retain_graph=True)[0] * n
                    g_geo = torch.autograd.grad(geo, self.student, retain_graph=True)[0] * n
                    grad = torch.autograd.grad(expected, self.student)[0]
                    moments = torch.stack((g_fkl.new_tensor(n), g_fkl.square().sum(),
                                           g_geo.square().sum(), (g_fkl * g_geo).sum()))
                    for chunk in (1, 3, 100):
                        loss, actual_fkl, actual_geo, stats = dla.dlakd(
                            self.student, self.teacher, self.labels, self.features,
                            beta=beta, student_temp=temp, chunk_size=chunk,
                            amid_alpha=alpha, amid_lam=lam, return_grad_stats=True,
                        )
                        torch.testing.assert_close(loss, expected)
                        torch.testing.assert_close(actual_fkl, fkl)
                        torch.testing.assert_close(actual_geo, geo)
                        torch.testing.assert_close(stats, moments)
                        torch.testing.assert_close(torch.autograd.grad(loss, self.student)[0], grad)
                        self.assertFalse(stats.requires_grad)
        self.assertIsNone(self.teacher.grad)

    def test_amid_beta_zero_no_features(self):
        expected, fkl, _ = self.dense_reference(self.student, 0., 2., -5., .5)
        loss, actual_fkl, geo, stats = dla.dlakd(
            self.student, self.teacher, self.labels, beta=0., student_temp=2.,
            amid_alpha=-5., amid_lam=.5, return_grad_stats=True,
        )
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(actual_fkl, fkl)
        self.assertEqual(geo.item(), 0.)
        self.assertTrue((stats[2:] == 0).all())
        torch.testing.assert_close(torch.autograd.grad(loss, self.student)[0],
                                   torch.autograd.grad(expected, self.student)[0])

    def test_amid_endpoints(self):
        kwargs = dict(beta=2000., student_temp=2., return_grad_stats=True)
        original = dla.dlakd(self.student, self.teacher, self.labels, self.features, **kwargs)
        lam_zero = dla.dlakd(self.student, self.teacher, self.labels, self.features, amid_lam=0., **kwargs)
        for a, b in zip(original, lam_zero):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        loss, fkl, geo, stats = dla.dlakd(self.student, self.teacher, self.labels, self.features, amid_lam=1., **kwargs)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(fkl.item(), 0.)
        self.assertEqual(geo.item(), 0.)
        self.assertTrue((stats[1:] == 0).all())
        torch.testing.assert_close(torch.autograd.grad(loss, self.student)[0], torch.zeros_like(self.student))

    def test_amid_gradcheck(self):
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: dla.dlakd(z, self.teacher, self.labels, self.features, beta=2000.,
                                 student_temp=2., amid_alpha=-5., amid_lam=.5, chunk_size=2),
            (self.student,), fast_mode=True,
        ))

    def test_amid_extreme_logits_mixed_precision_and_mask(self):
        student = (self.student.detach() * 200.).to(torch.bfloat16).requires_grad_(True)
        teacher = (self.teacher.detach() * 200.).to(torch.bfloat16)
        loss, _, _, stats = dla.dlakd(student, teacher, self.labels, self.features,
                                      beta=2000., amid_alpha=-5., amid_lam=.5, return_grad_stats=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(stats).all())
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertTrue((student.grad[~self.mask] == 0).all())
        empty = torch.full_like(self.labels, -100)
        loss, _, _, stats = dla.dlakd(student, teacher, empty, self.features,
                                      beta=2000., amid_lam=.5, return_grad_stats=True)
        self.assertEqual(loss.item(), 0.)
        self.assertTrue((stats == 0).all())

    def test_amid_token_masked_in_both_distributions(self):
        student = self.student.detach().clone()
        teacher = self.teacher.detach().clone()
        student[..., 0] = teacher[..., 0] = -float("inf")
        student.requires_grad_(True)
        loss, _, _, stats = dla.dlakd(student, teacher, self.labels, self.features,
                                      beta=2000., amid_lam=.5, return_grad_stats=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(stats).all())
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertTrue((student.grad[..., 0] == 0).all())

    def test_gradient_statistics_match_separate_autograd(self):
        n = int(self.mask.sum())
        for beta, temp in [(2., 1.), (1000., 2.)]:
            _, fkl, geo = self.dense_reference(self.student, beta, temp)
            g_fkl = torch.autograd.grad(fkl, self.student, retain_graph=True)[0][self.mask] * n
            g_geo = torch.autograd.grad(geo, self.student)[0][self.mask] * n
            expected = torch.stack((g_fkl.new_tensor(n), g_fkl.square().sum(),
                                    g_geo.square().sum(), (g_fkl * g_geo).sum()))
            for chunk in [1, 3, 100]:
                loss, _, _, stats = dla.dlakd(self.student, self.teacher, self.labels, self.features,
                    beta=beta, chunk_size=chunk, student_temp=temp, return_grad_stats=True)
                original_loss = dla.dlakd(self.student, self.teacher, self.labels, self.features,
                    beta=beta, chunk_size=chunk, student_temp=temp)
                torch.testing.assert_close(stats, expected)
                self.assertFalse(stats.requires_grad)
                torch.testing.assert_close(loss, original_loss, rtol=0, atol=0)
                torch.testing.assert_close(torch.autograd.grad(loss, self.student)[0],
                    torch.autograd.grad(original_loss, self.student)[0], rtol=0, atol=0)

    def test_gradient_statistics_zero_beta_and_empty_mask(self):
        _, _, _, stats = dla.dlakd(self.student, self.teacher, self.labels,
                                  beta=0., return_grad_stats=True)
        self.assertEqual(stats[0].item(), int(self.mask.sum()))
        self.assertGreater(stats[1].item(), 0.)
        self.assertTrue((stats[2:] == 0).all())
        _, _, _, stats = dla.dlakd(self.student, self.teacher, torch.full_like(self.labels, -100),
                                  beta=1., features=self.features, return_grad_stats=True)
        self.assertTrue((stats == 0).all())

    def test_identical_distributions(self):
        logits = self.teacher.detach().clone().requires_grad_(True)
        loss, fkl, geo = dla.dlakd(logits, self.teacher, self.labels, self.features, return_components=True)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(geo.item(), 0.)
        self.assertEqual(fkl.item(), 0.)
        torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.zeros_like(logits))

    def test_empty_mask(self):
        labels = torch.full_like(self.labels, -100)
        loss = dla.dlakd(self.student, self.teacher, labels, beta=0.)
        self.assertEqual(loss.item(), 0.)
        torch.testing.assert_close(torch.autograd.grad(loss, self.student)[0], torch.zeros_like(self.student))

    def test_finite_difference(self):
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: dla.dlakd(z, self.teacher, self.labels, self.features, chunk_size=2),
            (self.student,), fast_mode=True,
        ))

    def test_low_precision_gradient(self):
        student = self.student.detach().to(torch.bfloat16).requires_grad_(True)
        loss = dla.dlakd(student, self.teacher.detach().to(torch.bfloat16), self.labels, self.features)
        self.assertEqual(loss.dtype, torch.float32)
        (loss * 10.).backward()
        self.assertTrue(torch.isfinite(student.grad).all())

    def check_teacher(self, model, student):
        inputs = {"input_ids": torch.randint(0, 23, (2, 5))}
        labels = inputs["input_ids"].clone()
        labels[:, :2] = -100
        mask = labels.ne(-100)
        teacher_logits, features = dla.teacher_forward_with_dla(model, inputs, labels)
        self.assertEqual(len(features.components), 2 * model.config.num_hidden_layers + 1)
        self.assertEqual(features.final_residual.shape[0], int(mask.sum()))
        reconstructed = features.normalized_chunk(0, int(mask.sum()), torch.float32).sum(1)
        norm = model.transformer.ln_f if model.config.model_type == "gpt2" else model.model.norm
        if isinstance(norm, torch.nn.LayerNorm):
            reconstructed = reconstructed + norm.bias.detach()
        output = model.get_output_embeddings()
        torch.testing.assert_close(F.linear(reconstructed, output.weight.detach(), output.bias), teacher_logits[mask], atol=2e-6, rtol=1e-4)
        # Actual teacher/student with different depth and hidden dimensions.
        logits = student(**inputs, use_cache=False).logits
        loss = dla.dlakd(logits, teacher_logits, labels, features, chunk_size=2)
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        before = student.get_output_embeddings().weight.detach().clone()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(torch.equal(before, student.get_output_embeddings().weight))
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    def test_gpt2_teacher_decomposition_and_training_step(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        teacher = GPT2LMHeadModel(GPT2Config(vocab_size=23, n_embd=16, n_layer=2, n_head=2, n_positions=16, bos_token_id=0, eos_token_id=1))
        student = GPT2LMHeadModel(GPT2Config(vocab_size=23, n_embd=8, n_layer=1, n_head=2, n_positions=16, bos_token_id=0, eos_token_id=1))
        self.check_teacher(teacher, student)

    def test_llama_teacher_decomposition_and_training_step(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        teacher = LlamaForCausalLM(LlamaConfig(vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2))
        student = LlamaForCausalLM(LlamaConfig(vocab_size=23, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
        self.check_teacher(teacher, student)

    def test_other_rmsnorm_decoders(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM, MistralConfig, MistralForCausalLM
        for config, model in [(Qwen2Config, Qwen2ForCausalLM), (Qwen3Config, Qwen3ForCausalLM), (MistralConfig, MistralForCausalLM)]:
            with self.subTest(model=model.__name__):
                common = dict(vocab_size=23, intermediate_size=32, num_attention_heads=2, num_key_value_heads=2, bos_token_id=0, eos_token_id=1)
                teacher = model(config(hidden_size=16, num_hidden_layers=2, **common))
                student = model(config(hidden_size=8, num_hidden_layers=1, **common))
                self.check_teacher(teacher, student)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
