"""Separate processes and threads preserve independently committed records."""

from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from pathlib import Path
from threading import Barrier
import traceback
from unittest.mock import patch

from evalsense.evaluation import ResultRecord
from evalsense.workflow import Project, ProjectConflictError
from project_concurrency_fixture import ProjectConcurrencyFixture, generation_key


def _process_writer(storage, key_name, kind, status, barrier, results):
    """Load both snapshots before either process is allowed to write."""
    try:
        with patch("evalsense.workflow.project.PROJECTS_PATH", Path(storage)):
            project = Project("concurrent")
            key = generation_key(key_name)
            if kind == "evaluation":
                key = key.get_evaluation_record("exact")
            barrier.wait(timeout=30)
            try:
                project.update_record(key, ResultRecord(status=status))
            except ProjectConflictError:
                results.put(("conflict", key_name))
            else:
                results.put(("saved", key_name))
    except BaseException:
        results.put(("failed", traceback.format_exc()))


def _process_creator(storage, key_name, load_existing, barrier, results):
    """Make both constructors contend for the same previously absent project."""
    try:
        with patch("evalsense.workflow.project.PROJECTS_PATH", Path(storage)):
            barrier.wait(timeout=30)
            try:
                project = Project("created", load_existing=load_existing)
            except ValueError:
                results.put(("exists", key_name))
                return
            project.update_record(generation_key(key_name), ResultRecord())
            results.put(("opened", project.records.project_id))
    except BaseException:
        results.put(("failed", traceback.format_exc()))


class ProjectProcessTransactionTests(ProjectConcurrencyFixture):
    def run_pair(self, target, specifications):
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(2)
        results = context.Queue()
        processes = [
            context.Process(
                target=target,
                args=(str(self.storage), *specification, barrier, results),
            )
            for specification in specifications
        ]
        started = []
        try:
            for process in processes:
                process.start()
                started.append(process)
            reports = [results.get(timeout=45) for _ in processes]
            for process in processes:
                process.join(timeout=10)
                self.assertFalse(process.is_alive(), "A project writer did not finish")
                self.assertEqual(process.exitcode, 0)
            self.assertFalse(
                any(status == "failed" for status, _ in reports), reports
            )
            return reports
        finally:
            for process in started:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=10)
                process.close()
            results.close()
            results.join_thread()

    def test_processes_preserve_distinct_generation_records(self):
        reports = self.run_pair(
            _process_writer,
            [("first", "generation", "success"), ("second", "generation", "success")],
        )
        self.assertEqual([status for status, _ in reports], ["saved", "saved"])
        self.assertEqual(
            Project("concurrent").records.generation,
            {
                self.first_key: ResultRecord(status="success"),
                self.second_key: ResultRecord(status="success"),
            },
        )

    def test_processes_preserve_distinct_evaluation_records(self):
        reports = self.run_pair(
            _process_writer,
            [("first", "evaluation", "success"), ("second", "evaluation", "success")],
        )
        self.assertEqual([status for status, _ in reports], ["saved", "saved"])
        self.assertEqual(
            Project("concurrent").records.evaluation,
            {
                self.first_key.get_evaluation_record("exact"): ResultRecord(
                    status="success"
                ),
                self.second_key.get_evaluation_record("exact"): ResultRecord(
                    status="success"
                ),
            },
        )

    def test_processes_preserve_updates_to_different_record_maps(self):
        reports = self.run_pair(
            _process_writer,
            [("first", "generation", "success"), ("second", "evaluation", "success")],
        )
        self.assertEqual([status for status, _ in reports], ["saved", "saved"])
        reopened = Project("concurrent")
        self.assertEqual(
            reopened.records.generation,
            {self.first_key: ResultRecord(status="success")},
        )
        self.assertEqual(
            reopened.records.evaluation,
            {
                self.second_key.get_evaluation_record("exact"): ResultRecord(
                    status="success"
                )
            },
        )

    def test_processes_reject_same_key_with_identical_started_values(self):
        reports = self.run_pair(
            _process_writer,
            [("first", "generation", "started"), ("first", "generation", "started")],
        )
        self.assertCountEqual(
            [status for status, _ in reports], ["saved", "conflict"]
        )
        self.assertEqual(
            Project("concurrent").records.generation,
            {self.first_key: ResultRecord()},
        )

    def test_concurrent_creators_share_one_project_incarnation(self):
        reports = self.run_pair(
            _process_creator, [("first", True), ("second", True)]
        )
        self.assertEqual([status for status, _ in reports], ["opened", "opened"])
        self.assertEqual(reports[0][1], reports[1][1])
        reopened = Project("created")
        self.assertEqual(reopened.records.project_id, reports[0][1])
        self.assertEqual(
            reopened.records.generation,
            {self.first_key: ResultRecord(), self.second_key: ResultRecord()},
        )

    def test_exclusive_create_preserves_the_winning_project(self):
        reports = self.run_pair(
            _process_creator, [("first", False), ("second", False)]
        )
        self.assertCountEqual(
            [status for status, _ in reports], ["opened", "exists"]
        )
        rejected_name = next(value for status, value in reports if status == "exists")
        accepted_id = next(value for status, value in reports if status == "opened")
        reopened = Project("created")
        self.assertEqual(reopened.records.project_id, accepted_id)
        self.assertEqual(len(reopened.records.generation), 1)
        self.assertNotIn(generation_key(rejected_name), reopened.records.generation)

    def test_threads_with_independent_instances_preserve_peer_updates(self):
        barrier = Barrier(2)

        def write(project, key):
            barrier.wait(timeout=10)
            project.update_record(key, ResultRecord())

        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [
                pool.submit(write, self.first, self.first_key),
                pool.submit(write, self.second, self.second_key),
            ]
            for task in pending:
                task.result(timeout=30)
        self.assertEqual(
            Project("concurrent").records.generation,
            {self.first_key: ResultRecord(), self.second_key: ResultRecord()},
        )

    def test_threads_sharing_one_instance_preserve_all_updates(self):
        barrier = Barrier(4)

        def write(worker):
            barrier.wait(timeout=10)
            for position in range(3):
                self.first.update_record(
                    generation_key(f"{worker}-{position}"), ResultRecord()
                )

        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = [pool.submit(write, worker) for worker in range(4)]
            for task in pending:
                task.result(timeout=30)
        expected = {
            generation_key(f"{worker}-{position}"): ResultRecord()
            for worker in range(4)
            for position in range(3)
        }
        self.assertEqual(Project("concurrent").records.generation, expected)
        self.assertEqual(self.first.records.generation, expected)
