"""Independent project instances must preserve unrelated registrations."""

from evalsense.evaluation import ResultRecord
from evalsense.workflow import Project
from project_concurrency_fixture import ProjectConcurrencyFixture


class ConcurrentProjectRecordTests(ProjectConcurrencyFixture):
    def test_distinct_generation_records_survive_stale_writer(self):
        first = ResultRecord(status="success")
        second = ResultRecord(status="error", error_message="second")
        self.first.update_record(self.first_key, first)
        self.second.update_record(self.second_key, second)
        self.assertEqual(
            Project("concurrent").records.generation,
            {self.first_key: first, self.second_key: second},
        )

    def test_distinct_evaluation_records_survive_stale_writer(self):
        first_key = self.first_key.get_evaluation_record("exact")
        second_key = self.first_key.get_evaluation_record("other")
        result = ResultRecord(status="success")
        self.first.update_record(first_key, result)
        self.second.update_record(second_key, result)
        self.assertEqual(
            Project("concurrent").records.evaluation,
            {first_key: result, second_key: result},
        )

    def test_generation_and_evaluation_updates_preserve_both_maps(self):
        evaluation_key = self.second_key.get_evaluation_record("exact")
        result = ResultRecord(status="success")
        self.first.update_record(self.first_key, result)
        self.second.update_record(evaluation_key, result)
        reopened = Project("concurrent")
        self.assertEqual(reopened.records.generation, {self.first_key: result})
        self.assertEqual(reopened.records.evaluation, {evaluation_key: result})

    def test_removal_preserves_peer_addition(self):
        self.first.update_record(self.first_key, ResultRecord())
        self.second.update_record(self.second_key, ResultRecord())
        self.first.remove_record(self.first_key)
        self.assertEqual(
            Project("concurrent").records.generation,
            {self.second_key: ResultRecord()},
        )
