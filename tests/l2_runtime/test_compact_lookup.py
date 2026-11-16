import unittest
from types import SimpleNamespace
import numpy as np
from flexkv.integration.sglang import lookup_metadata as c


class Contracts(unittest.TestCase):
    def test_equivalent_for_sparse_contiguous_empty_and_strided_bool_masks(self):
        rng = np.random.default_rng(60)
        for length in [0, 1, 255, 256, 4096, 102400]:
            ids = np.arange(length, dtype=np.int64)
            for mask in [
                np.zeros(length, dtype=bool),
                np.ones(length, dtype=bool),
                rng.integers(0, 2, size=length).astype(bool),
                np.tile([False, True], length)[: 2 * length : 2],
            ]:
                ref = np.zeros_like(ids[mask])
                got = c.placeholder(ids, mask)
                np.testing.assert_array_equal(got, ref)
                self.assertEqual(got.dtype, ref.dtype)
                self.assertEqual(c.count_mask(mask), mask.sum())
                if length:
                    self.assertFalse(got.flags.writeable)
                    self.assertEqual(got.strides, (0,))

    def test_constant_storage_even_for_100k_logical_slots(self):
        ids = np.arange(102400, dtype=np.int64)
        mask = np.ones_like(ids, dtype=bool)
        got = c.placeholder(ids, mask)
        self.assertEqual(got.size, 102400)
        self.assertEqual(got.base.nbytes, 8)
        with self.assertRaises(ValueError):
            got[0] = 1

    def test_page_conversion_keeps_original_destination_block_values(self):
        ids = np.arange(102400, dtype=np.int64)
        mask = np.ones_like(ids, dtype=bool)
        mask[:256] = False
        got = c.placeholder(ids, mask)
        ref = np.zeros_like(ids[mask])
        np.testing.assert_array_equal(got[::256] // 256, ref[::256] // 256)
        rebound = np.arange(got.size, dtype=np.int64) + 1024
        task = SimpleNamespace(slot_mapping=got, status="UNREADY")
        task.slot_mapping = rebound
        task.status = "READY"
        np.testing.assert_array_equal(task.slot_mapping, rebound)
        self.assertEqual(got.base.nbytes, 8)

    def test_integer_masks_keep_original_index_and_sum_semantics(self):
        ids = np.arange(12, dtype=np.int64)
        mask = np.array([2, 2, 5], dtype=np.int64)
        np.testing.assert_array_equal(
            c.placeholder(ids, mask), np.zeros_like(ids[mask])
        )
        self.assertEqual(c.count_mask(mask), 9)

    def test_shape_and_dtype_errors_preserve_numpy_failure(self):
        for ids, mask in [
            (np.arange(4, dtype=np.int64), np.ones(3, dtype=bool)),
            (np.arange(4, dtype=np.int64), np.array([5], dtype=np.int64)),
        ]:
            with self.assertRaises(IndexError):
                c.placeholder(ids, mask)

    def test_non_int64_ids_retain_original_owned_writable_result(self):
        ids = np.arange(6, dtype=np.int32)
        mask = np.ones(6, dtype=bool)
        got = c.placeholder(ids, mask)
        self.assertEqual(got.dtype, np.int32)
        self.assertTrue(got.flags.writeable)
        self.assertTrue(got.flags.owndata)


if __name__ == "__main__":
    unittest.main()
