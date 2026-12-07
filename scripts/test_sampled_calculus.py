"""Independent Decimal reference for the proposed Scarp sampled calculus kernels.

Runs only against a built compiler from the checked-out source; it is not an
oracle for an older published alpha.3 executable.
"""
import ast
from fractions import Fraction
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

EXECUTABLE = None


def source_call(name, x, y):
    xs = ','.join(repr(v) for v in x)
    ys = ','.join(repr(v) for v in y)
    return f'print({name}([{xs}],[{ys}]));'


def exact_integral(x, y):
    with localcontext() as context:
        context.prec = 200
        contributions = []
        for i in range(len(x) - 1):
            width = Decimal.from_float(x[i + 1]) - Decimal.from_float(x[i])
            pair = Decimal.from_float(y[i]) + Decimal.from_float(y[i + 1])
            contributions.append(width * pair / 2)
        result = sum(contributions, Decimal(0))
        # A fixed ULP count of the *final* result is unsound when signed
        # interval areas nearly cancel: rounding of their widths/products
        # is conditioned on the sum of absolute contributions.
        variation = sum((abs(v) for v in contributions), Decimal(0))
        return float(result), float(variation)


def exact_slopes(x, y):
    with localcontext() as context:
        context.prec = 200
        return [
            float(
                (Decimal.from_float(y[i + 1]) - Decimal.from_float(y[i])) /
                (Decimal.from_float(x[i + 1]) - Decimal.from_float(x[i]))
            )
            for i in range(len(x) - 1)
        ]


def almost_ulp(actual, expected, ulps=12):
    if not math.isfinite(actual):
        return False
    return abs(actual - expected) <= ulps * math.ulp(expected)


class SampledCalculusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if EXECUTABLE is None:
            raise unittest.SkipTest('pass the built Scarp executable')

    def run_source(self, source, *flags, command='exec'):
        with tempfile.TemporaryDirectory(prefix='scarp-samples-') as folder:
            path = Path(folder) / 'measurements.srp'
            path.write_text(source, encoding='utf-8')
            return subprocess.run(
                [str(EXECUTABLE), command, *flags, str(path)],
                capture_output=True, check=False,
            )

    def test_integrals_against_independent_decimal(self):
        maximum = sys.float_info.max
        tiny = math.ulp(0.0)
        cases = [
            ([0.0, 1.0], [maximum, maximum]),
            ([0.0, 1.0], [tiny, tiny]),
            ([0.0, 1.0e308], [tiny, 0.0]),
            ([0.0, 1.0e308], [tiny, 2.0 * tiny]),
            ([0.0, tiny], [maximum, 0.0]),
            ([0.0, 1.0e308], [-maximum, maximum]),
            ([0.0, 1.0, 3.0], [0.0, 2.0, 6.0]),
            ([0.0, 1.0, 2.0], [1.0, 0.0, -1.0]),
        ]
        rng = random.Random(20261107)
        for exponent in [-500, -100, -1, 0, 100, 500]:
            for count in [2, 3, 7, 16]:
                x = [rng.uniform(-4.0, 4.0)]
                for _ in range(count - 1):
                    x.append(x[-1] + rng.uniform(0.25, 10.0))
                y = [math.ldexp(rng.uniform(-1.0, 1.0), exponent)
                     for _ in range(count)]
                cases.append((x, y))
        for x, y in cases:
            with self.subTest(x=x, y=y):
                expected, variation = exact_integral(x, y)
                actual = self.run_source(source_call('sample_area', x, y))
                self.assertEqual(actual.returncode, 0, actual.stderr.decode())
                self.assertEqual(actual.stderr, b'')
                observed = float(actual.stdout)
                # Scarp compensates the accumulated contributions; its
                # per-interval binary64 widths and products still round.
                bound = max(
                    12 * math.ulp(expected),
                    4 * sys.float_info.epsilon * variation,
                )
                self.assertTrue(
                    math.isfinite(observed) and abs(observed - expected) <= bound,
                    (observed, expected, bound),
                )

    def test_single_interval_subnormal_rounding_against_exact_rationals(self):
        tiny = math.ulp(0.0)
        normal = sys.float_info.min
        inputs = [
            ([0.0, width / 256], [sign * value, 0.0])
            for width in [1, 64, 65, 127, 128, 129, 191, 192, 193, 255]
            for value in [3 * tiny, 5 * tiny, normal - tiny, normal + tiny]
            for sign in [-1, 1]
        ]
        source = '\n'.join(
            source_call(name, x, y)
            for x, y in inputs
            for name in ['sample_area', 'sample_cumulative_area']
        )
        actual = self.run_source(source)
        self.assertEqual(actual.returncode, 0, actual.stderr.decode())
        output = actual.stdout.decode().splitlines()
        self.assertEqual(len(output), 2 * len(inputs))
        for index, (x, y) in enumerate(inputs):
            with self.subTest(x=x, y=y):
                exact = Fraction(x[1]) * Fraction(y[0]) / 2
                self.assertEqual(float(output[2 * index]), float(exact))
                prefix = ast.literal_eval(output[2 * index + 1])
                self.assertEqual(prefix, [0.0, float(exact)])

    def test_interval_derivatives_against_independent_decimal(self):
        maximum = sys.float_info.max
        cases = [
            ([0.0, 1.0e308], [-maximum, maximum]),
            ([0.0, 1.0, 3.0], [0.0, 2.0, 6.0]),
            ([0.0, 1.0, 3.0, 4.0], [0.0, 1.0, 9.0, 16.0]),
        ]
        rng = random.Random(20261107)
        for count in [2, 3, 7, 16]:
            x = [0.0]
            for _ in range(count - 1):
                x.append(x[-1] + rng.uniform(0.5, 8.0))
            y = [rng.uniform(-100.0, 100.0) for _ in range(count)]
            cases.append((x, y))
        for x, y in cases:
            with self.subTest(x=x, y=y):
                actual = self.run_source(source_call('sample_slopes', x, y))
                self.assertEqual(actual.returncode, 0, actual.stderr.decode())
                self.assertEqual(actual.stderr, b'')
                values = ast.literal_eval(actual.stdout.decode())
                expected = exact_slopes(x, y)
                self.assertEqual(len(values), len(expected))
                for value, reference in zip(values, expected):
                    self.assertTrue(almost_ulp(value, reference),
                                    (value, reference))

    def test_cumulative_areas_against_independent_decimal(self):
        tiny = math.ulp(0.0)
        cases = [
            ([0.0, 1.0, 3.0], [0.0, 2.0, 6.0]),
            ([0.0, 1.0, 2.0, 3.0], [2.0e16, 0.0, 2.0, -2.0e16]),
            ([0.0, 1.0e308], [tiny, 0.0]),
        ]
        rng = random.Random(20261108)
        for count in [2, 3, 8, 16]:
            x = [0.0]
            for _ in range(count - 1):
                x.append(x[-1] + rng.uniform(0.5, 6.0))
            y = [rng.uniform(-30.0, 30.0) for _ in range(count)]
            cases.append((x, y))
        for x, y in cases:
            with self.subTest(x=x, y=y):
                actual = self.run_source(source_call('sample_cumulative_area', x, y))
                self.assertEqual(actual.returncode, 0, actual.stderr.decode())
                self.assertEqual(actual.stderr, b'')
                values = ast.literal_eval(actual.stdout.decode())
                self.assertEqual(len(values), len(x))
                self.assertEqual(values[0], 0.0)
                for i, observed in enumerate(values[1:], start=1):
                    expected, variation = exact_integral(x[:i + 1], y[:i + 1])
                    bound = max(
                        12 * math.ulp(expected),
                        4 * sys.float_info.epsilon * variation,
                    )
                    self.assertTrue(
                        math.isfinite(observed) and abs(observed - expected) <= bound,
                        (i, observed, expected, bound),
                    )

    def test_domain_diagnostic_is_atomic_but_static_verify_is_inert(self):
        source = 'print("hidden"); print(sample_area([0.0,0.0],[1.0,2.0]));'
        result = self.run_source(source, '--diagnostic-format=json')
        self.assertEqual((result.returncode, result.stdout), (1, b''))
        diagnostic = json.loads(result.stderr)
        self.assertEqual((diagnostic['schema_version'], diagnostic['code']),
                         (1, 'E0034'))
        self.assertIn('strictly increasing', diagnostic['message'])
        static = self.run_source(source, command='verify')
        self.assertEqual((static.returncode, static.stdout, static.stderr),
                         (0, b'', b''))

    def test_exact_payload_limit_after_vector_inputs(self):
        source = 'print(sample_slopes([0.0,1.0,3.0],[0.0,2.0,6.0]));'
        success = self.run_source(source, '--max-vector-bytes', '64')
        self.assertEqual((success.returncode, success.stdout, success.stderr),
                         (0, b'[2.0, 2.0]\n', b''))
        failure = self.run_source(
            source, '--max-vector-bytes', '63', '--diagnostic-format=json',
        )
        self.assertEqual((failure.returncode, failure.stdout), (1, b''))
        self.assertEqual(json.loads(failure.stderr)['code'], 'E0036')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('usage: python scripts/test_sampled_calculus.py PATH_TO_SCARP')
    EXECUTABLE = Path(sys.argv.pop(1)).resolve()
    unittest.main()
