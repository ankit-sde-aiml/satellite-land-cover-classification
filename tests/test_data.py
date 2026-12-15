import unittest
from io import StringIO
from src.data import load, CENTRAL

class TestData(unittest.TestCase):
    def test_valid(self):
        df = load(StringIO(' '.join(['42']*36+['1'])),1)
        self.assertEqual(df.shape,(1,37))
        self.assertEqual(CENTRAL,['p5_b1','p5_b2','p5_b3','p5_b4'])
    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            load(StringIO(' '.join(['42']*36+['6'])))
    def test_invalid_range(self):
        with self.assertRaises(ValueError):
            load(StringIO(' '.join(['256']*36+['1'])))
