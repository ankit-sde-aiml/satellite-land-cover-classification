import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from src.data import FEATURES, CENTRAL, LABELS
from src.benchmark import benchmark, feature_sets

class TestBenchmark(unittest.TestCase):
    def test_feature_sets(self):
        self.assertEqual(feature_sets()["central"],CENTRAL)
        self.assertEqual(len(feature_sets()["neighborhood"]),36)
        self.assertNotIn("label",feature_sets()["neighborhood"])

    def test_smoke(self):
        rng=np.random.default_rng(42)
        labels=np.repeat(sorted(LABELS),8)
        df=pd.DataFrame(rng.integers(0,256,(len(labels),36)),columns=FEATURES)
        df["label"]=labels
        train=df.groupby("label").head(6)
        test=df.groupby("label").tail(2)
        with tempfile.TemporaryDirectory() as directory:
            table=benchmark(train,test,directory,folds=2,jobs=1,specs={"tree":(DecisionTreeClassifier(random_state=42),{"max_depth":[2,3]})})
            self.assertEqual(len(table),2)
            self.assertTrue(table.test_macro_f1.between(0,1).all())
            for filename in ["benchmark.csv","selected_by_cv.csv","predictions.csv","feature_ablation.csv","feature_ablation.png"]:
                self.assertTrue((Path(directory)/filename).exists())
