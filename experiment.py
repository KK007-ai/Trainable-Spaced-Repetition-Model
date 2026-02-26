import argparse
import csv
import gzip
import math
import os
import random

from collections import defaultdict, namedtuple

MIN_HALF_LIFE = 15.0 / (24 * 60)
MAX_HALF_LIFE = 274.

Instance = namedtuple('Instance', 'p t fv h a lang right wrong ts uid lexeme'.split())


class SpacedRepetitionModel:

    def __init__(self, method='hlr'):
        self.method = method
        self.weights = defaultdict(float)
        self.fcounts = defaultdict(int)
        self.lrate = 0.001

    # -------- SAFE POWER (fix overflow) --------
    def safe_power(self, exponent):
        MAX_EXP = math.log(MAX_HALF_LIFE, 2)
        exponent = min(exponent, MAX_EXP)
        return 2 ** exponent

    # -------- PREDICT --------
    def predict(self, inst):

        if self.method == 'hlr':
            dp = sum(self.weights[k] * x for k, x in inst.fv)
            h = min(max(2 ** dp, MIN_HALF_LIFE), MAX_HALF_LIFE)
            p = 2 ** (-inst.t / h)
            return pclip(p), h

        elif self.method == 'leitner':
            h = hclip(self.safe_power(inst.fv[0][1]))
            p = 2 ** (-inst.t / h)
            return pclip(p), h

        elif self.method == 'pimsleur':
            exponent = 2.35 * inst.fv[0][1] - 16.46
            h = hclip(self.safe_power(exponent))
            p = 2 ** (-inst.t / h)
            return pclip(p), h

        elif self.method == 'lr':
            dp = sum(self.weights[k] * x for k, x in inst.fv)
            p = 1 / (1 + math.exp(-dp))
            return pclip(p), random.random()

    # -------- TRAIN --------
    def train(self, trainset):
        if self.method in ['leitner', 'pimsleur']:
            return

        random.shuffle(trainset)

        for inst in trainset:
            p, _ = self.predict(inst)

            for k, x in inst.fv:
                rate = self.lrate / math.sqrt(1 + self.fcounts[k])
                self.weights[k] -= rate * (p - inst.p) * x
                self.fcounts[k] += 1

    # -------- EVAL --------
    def eval(self, testset):

        p_true, p_pred = [], []
        h_true, h_pred = [], []

        for inst in testset:
            p, h = self.predict(inst)
            p_true.append(inst.p)
            p_pred.append(p)
            h_true.append(inst.h)
            h_pred.append(h)

        import numpy as np

        mae_p = np.mean(np.abs(np.array(p_true) - np.array(p_pred)))
        mae_h = np.mean(np.abs(np.array(h_true) - np.array(h_pred)))

        print(f"\nMODEL: {self.method}")
        print(f"MAE(p): {mae_p:.4f}")
        print(f"MAE(h): {mae_h:.4f}")

        return p_true, p_pred, h_true, h_pred


# -------- HELPERS --------

def pclip(p):
    return min(max(p, 0.0001), 0.9999)


def hclip(h):
    return min(max(h, MIN_HALF_LIFE), MAX_HALF_LIFE)


# -------- DATA LOADING --------

def read_data(input_file, method, max_lines=None):

    print("reading data...")
    instances = []

    if input_file.endswith(".gz"):
        f = gzip.open(input_file, 'rt', encoding='utf-8')
    else:
        f = open(input_file, 'r', encoding='utf-8')

    reader = csv.DictReader(f)

    for i, row in enumerate(reader):

        if max_lines and i >= max_lines:
            break

        p = pclip(float(row['p_recall']))
        t = float(row['delta']) / (60 * 60 * 24)
        h = hclip(-t / math.log(p, 2))

        seen = int(row['history_seen'])
        right = int(row['history_correct'])
        wrong = seen - right

        fv = []

        if method == 'leitner':
            fv.append(('diff', right - wrong))
        elif method == 'pimsleur':
            fv.append(('total', right + wrong))
        else:
            fv.append(('right', math.sqrt(1 + right)))
            fv.append(('wrong', math.sqrt(1 + wrong)))

        if method == 'lr':
            fv.append(('time', t))

        fv.append(('bias', 1.0))

        instances.append(Instance(p, t, fv, h, 0, "", right, wrong, 0, "", ""))

    split = int(0.9 * len(instances))
    return instances[:split], instances[split:]


# -------- MAIN --------

argparser = argparse.ArgumentParser()
argparser.add_argument('-m', default='hlr')
argparser.add_argument('-x', type=int, default=None)
argparser.add_argument('input_file')


if __name__ == "__main__":

    args = argparser.parse_args()

    trainset, testset = read_data(args.input_file, args.m, args.x)

    print(f"|train| = {len(trainset)}")
    print(f"|test|  = {len(testset)}")

    model = SpacedRepetitionModel(method=args.m)
    model.train(trainset)

    p_true, p_pred, h_true, h_pred = model.eval(testset)

    # ✅ CREATE RESULTS FOLDER
    if not os.path.exists("results"):
        os.makedirs("results")

    # ✅ SAVE FILE (THIS FIXES YOUR ERROR)
    output_file = f"results/{args.m}.preds"

    with open(output_file, "w") as f:
        f.write("p_true\tp_pred\th_true\th_pred\n")
        for i in range(len(p_true)):
            f.write(f"{p_true[i]}\t{p_pred[i]}\t{h_true[i]}\t{h_pred[i]}\n")

    print(f"\nSaved predictions to: {output_file}")