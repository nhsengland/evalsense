from pathlib import Path
from unittest.mock import patch

from inspect_ai.log import read_eval_log

from evalsense.evaluation import GenerationSource, RecordStatus, ResultRecord
from evalsense.workflow import Project

from project_log_fixture import ProjectLogFixture


class ProjectLogReferenceTests(ProjectLogFixture):
    def test_direct_references_are_protected_across_both_record_maps(self):
        in_generation = self.write_log(
            self.project.generation_log_path / "shared.json", "error"
        )
        in_evaluation = self.write_log(
            self.project.evaluation_log_path / "shared.eval", "cancelled"
        )
        contents = {path: path.read_bytes() for path in (in_generation, in_evaluation)}
        statuses: tuple[RecordStatus, ...] = (
            "started", "success", "error", "cancelled"
        )
        for status in statuses:
            with self.subTest(status=status):
                self.project.update_record(
                    self.experiment.generation_record,
                    ResultRecord(status=status, log_location=str(in_evaluation)),
                )
                self.project.update_record(
                    self.experiment.evaluation_record,
                    ResultRecord(status=status, log_location=str(in_generation)),
                )

                self.assertEqual(self.project.get_untracked_log_paths("generation"), [])
                self.assertEqual(self.project.get_untracked_log_paths("evaluation"), [])
                self.project.cleanup_incomplete_logs()

                self.assertEqual(
                    {path: path.read_bytes() for path in contents}, contents
                )

    def test_generation_source_is_protected_without_a_direct_generation_record(self):
        source = self.write_log(self.project.generation_log_path / "old.json", "error")
        evaluation = self.write_log(
            self.project.evaluation_log_path / "evaluation.eval", "error"
        )
        provenance = GenerationSource.capture(source)
        contents = source.read_bytes()
        statuses: tuple[RecordStatus, ...] = (
            "started", "success", "error", "cancelled"
        )
        for status in statuses:
            with self.subTest(status=status):
                # Older projects can contain a successful evaluation after the
                # direct generation record is gone. New writes require a live source.
                saved = self.project.records.model_copy(deep=True)
                saved.evaluation[self.experiment.evaluation_record] = ResultRecord(
                    status=status,
                    log_location=str(evaluation),
                    source_generation=provenance,
                )
                metadata = self.project.project_path / Project.METADATA_FILE
                metadata.write_text(saved.model_dump_json(), encoding="utf-8")
                reopened = Project(self.project.name)

                self.assertEqual(reopened.records.generation, {})
                self.assertEqual(reopened.get_untracked_log_paths("generation"), [])
                reopened.cleanup_incomplete_logs()

                self.assertEqual(source.read_bytes(), contents)
                self.assertEqual(
                    reopened.records.evaluation[self.experiment.evaluation_record]
                    .source_generation,
                    provenance,
                )

    def test_source_reference_in_generation_metadata_is_also_protected(self):
        source = self.write_log(self.project.generation_log_path / "source.eval", "error")
        self.project.update_record(
            self.experiment.generation_record,
            ResultRecord(status="error", source_generation=GenerationSource.capture(source)),
        )
        contents = source.read_bytes()

        self.assertEqual(self.project.get_untracked_log_paths("generation"), [])
        self.project.cleanup_incomplete_logs()

        self.assertEqual(source.read_bytes(), contents)

    def test_resolved_aliases_protect_direct_and_source_references(self):
        source = self.write_log(self.project.generation_log_path / "source.json", "error")
        evaluation = self.write_log(
            self.project.evaluation_log_path / "evaluation.json", "error"
        )
        for root in (self.project.generation_log_path, self.project.evaluation_log_path):
            (root / "nested").mkdir()
        source_alias = source.parent / "nested" / ".." / source.name
        evaluation_alias = evaluation.parent / "nested" / ".." / evaluation.name
        self.project.update_record(
            self.experiment.evaluation_record,
            ResultRecord(
                status="error",
                log_location=str(evaluation_alias),
                source_generation=GenerationSource(
                    log_location=str(source_alias),
                    sha256=GenerationSource.capture(source).sha256,
                ),
            ),
        )
        contents = {path: path.read_bytes() for path in (source, evaluation)}

        self.assertEqual(self.project.get_untracked_log_paths("generation"), [])
        self.assertEqual(self.project.get_untracked_log_paths("evaluation"), [])
        self.project.cleanup_incomplete_logs()

        self.assertEqual({path: path.read_bytes() for path in contents}, contents)

    def test_cleanup_preserves_metadata_including_missing_and_source_references(self):
        source = self.write_log(self.project.generation_log_path / "old.json", "error")
        evaluation = self.write_log(
            self.project.evaluation_log_path / "recorded.eval", "error"
        )
        failed = self.write_log(self.project.generation_log_path / "failed.json", "error")
        successful = self.write_log(self.project.generation_log_path / "saved.eval")
        self.project.update_record(
            self.experiment.generation_record,
            ResultRecord(
                status="error",
                log_location=str(self.project.generation_log_path / "missing.json"),
            ),
        )
        self.project.update_record(
            self.experiment.evaluation_record,
            ResultRecord(
                status="error",
                log_location=str(evaluation),
                source_generation=GenerationSource.capture(source),
            ),
        )
        metadata_path = self.project.project_path / Project.METADATA_FILE
        metadata = metadata_path.read_bytes()
        records = self.project.records.model_dump()
        contents = {path: path.read_bytes() for path in (source, evaluation, successful)}

        reopened = Project(self.project.name)
        self.assertEqual(
            reopened.get_untracked_log_paths("generation"), sorted([failed, successful])
        )
        reopened.cleanup_incomplete_logs()

        self.assertFalse(failed.exists())
        self.assertEqual(metadata_path.read_bytes(), metadata)
        self.assertEqual(reopened.records.model_dump(), records)
        self.assertEqual({path: path.read_bytes() for path in contents}, contents)

    def test_new_reference_is_rechecked_before_deleting_a_parsed_log(self):
        path = self.write_log(self.project.generation_log_path / "failure.json", "error")
        contents = path.read_bytes()

        def read_and_register(location):
            log = read_eval_log(location)
            self.project.update_record(
                self.experiment.generation_record,
                ResultRecord(status="error", log_location=str(path)),
            )
            return log

        with patch(
            "evalsense.workflow.project.read_eval_log", side_effect=read_and_register
        ):
            self.project.cleanup_incomplete_logs()

        self.assertEqual(path.read_bytes(), contents)
        self.assertEqual(self.project.get_untracked_log_paths("generation"), [])

    def test_case_aliases_protect_direct_and_source_references(self):
        source = self.write_log(self.project.generation_log_path / "source.json", "error")
        evaluation = self.write_log(
            self.project.evaluation_log_path / "evaluation.json", "error"
        )
        source_alias = source.with_name(source.name.upper())
        evaluation_alias = evaluation.with_name(evaluation.name.upper())
        if not source_alias.exists() or not evaluation_alias.exists():
            self.skipTest("The filesystem distinguishes filename case")
        self.assertTrue(source.samefile(source_alias))
        self.assertTrue(evaluation.samefile(evaluation_alias))
        self.project.update_record(
            self.experiment.evaluation_record,
            ResultRecord(
                status="error",
                log_location=str(evaluation_alias),
                source_generation=GenerationSource(
                    log_location=str(source_alias),
                    sha256=GenerationSource.capture(source).sha256,
                ),
            ),
        )
        contents = {path: path.read_bytes() for path in (source, evaluation)}

        self.assertEqual(self.project.get_untracked_log_paths("generation"), [])
        self.assertEqual(self.project.get_untracked_log_paths("evaluation"), [])
        self.project.cleanup_incomplete_logs()

        self.assertEqual({path: path.read_bytes() for path in contents}, contents)

    def test_unverifiable_reference_keeps_candidate_files(self):
        reference = self.write_log(
            self.project.evaluation_log_path / "reference.json", "error"
        )
        candidate = self.write_log(
            self.project.generation_log_path / "candidate.json", "error"
        )
        self.project.update_record(
            self.experiment.evaluation_record,
            ResultRecord(status="error", log_location=str(reference)),
        )
        contents = candidate.read_bytes()

        with patch.object(Path, "samefile", side_effect=PermissionError("cannot stat")):
            self.project.cleanup_incomplete_logs()

        self.assertEqual(candidate.read_bytes(), contents)
