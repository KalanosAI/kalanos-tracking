"""Regression tests for the tracking report summary boundary."""

from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase

from kalanos_tracking.report import _summarize


class ReportSchemaCompatibilityTests(TestCase):
    def test_supported_schemas_preserve_episode_counts_and_undefined_readiness(self):
        raw = b'original report bytes'
        for schema in ('8.2.0', '8.3.0', '8.4.0'):
            with self.subTest(schema=schema):
                report = SimpleNamespace(
                    schema_version=schema,
                    readiness=SimpleNamespace(score=None),
                    score=SimpleNamespace(score=91.5),
                    eligibility_counts=SimpleNamespace(
                        total=10, pass_count=6, review=2, blocked=1, unknown=1
                    ),
                )
                summary = _summarize(report, raw).summary
                self.assertEqual(
                    summary['metrics'],
                    {
                        'descriptive_score': 91.5,
                        'episodes_total': 10,
                        'episodes_pass': 6,
                        'episodes_review': 2,
                        'episodes_blocked': 1,
                        'episodes_unknown': 1,
                    },
                )
                self.assertEqual(summary['metadata']['schema_version'], schema)
                self.assertIs(summary['metadata']['readiness_defined'], False)
                self.assertEqual(summary['metadata']['report_sha256'], sha256(raw).hexdigest())

    def test_defined_zero_readiness_is_preserved(self):
        report = SimpleNamespace(
            schema_version='8.3.0', readiness=SimpleNamespace(score=0.0)
        )
        summary = _summarize(report, b'original report bytes').summary
        self.assertEqual(summary['metrics']['readiness_score'], 0.0)
        self.assertIs(summary['metadata']['readiness_defined'], True)

    def test_unknown_schema_is_rejected(self):
        for schema in ('8.5.0', '9.0.0'):
            with self.subTest(schema=schema):
                with self.assertRaisesRegex(ValueError, 'Unsupported report schema'):
                    _summarize(SimpleNamespace(schema_version=schema), b'')
