import unittest

import numpy as np
from lab import batches, evaluate, gradient, initialize, pack, prune, train, unpack


class Lab(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)
        self.net = initialize(self.rng)

    def test_embedding_gradient_repeated_token(self):
        net = {k: w.astype(float) for k, w in self.net.items()}
        x, y = batches(b"aaaaaaabaa")
        _, grads = gradient(net, x, y)

        def loss_at(step):
            tmp = {**net, "embed": net["embed"].copy()}
            tmp["embed"][97, 0] += step
            return gradient(tmp, x, y)[0]

        numeric = (loss_at(1e-5) - loss_at(-1e-5)) / 2e-5
        self.assertAlmostEqual(grads["embed"][97, 0], numeric)

    def test_pruning_and_zero_scale(self):
        state = pack(prune(self.net, 1))
        self.assertTrue(all(np.all(a == 0) for a in unpack(state).values()))
        self.assertTrue(np.all(self.net["head"] != 0))
        with self.assertRaises(ValueError):
            prune(self.net, -1)

    def test_roundtrip(self):
        state = pack(self.net)
        for k, w in unpack(state).items():
            self.assertEqual(state[k].dtype, np.int8)
            self.assertTrue(
                (np.abs(w - self.net[k]) <= state[k + "_scale"] / 2 + 1e-7).all()
            )

    def test_head_tuning(self):
        initial = {k: w.copy() for k, w in self.net.items()}
        data = b"abcdef" * 12
        train(self.net, data, self.rng, 50, 0.25, head_only=True)
        for k in ["embed", "hidden"]:
            np.testing.assert_array_equal(self.net[k], initial[k])
        self.assertLess(evaluate(self.net, data), evaluate(initial, data))
