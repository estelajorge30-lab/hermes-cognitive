"""Cola durable: dedupe, lease, reintentos y liberación sin gastar intentos."""

from helpers import TempHomeTest

from hermes_cognitive import jobs
from hermes_cognitive.store import open_for_home


class JobsTest(TempHomeTest):
    def setUp(self):
        super().setUp()
        self.store = open_for_home(self.home)
        self.conn = self.store.conn

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def test_dedupe_while_pending(self):
        self.assertTrue(jobs.enqueue(self.conn, "process_session", {"session_id": "a"}, dedupe_key="process:a"))
        self.assertFalse(jobs.enqueue(self.conn, "process_session", {"session_id": "a"}, dedupe_key="process:a"))
        job = jobs.claim(self.conn)
        jobs.complete(self.conn, job["id"])
        self.assertTrue(jobs.enqueue(self.conn, "process_session", {"session_id": "a"}, dedupe_key="process:a"))

    def test_claimed_job_is_not_claimed_twice(self):
        jobs.enqueue(self.conn, "embed", {"owners": []})
        self.assertIsNotNone(jobs.claim(self.conn))
        self.assertIsNone(jobs.claim(self.conn))

    def test_expired_lease_is_reclaimable(self):
        jobs.enqueue(self.conn, "embed", {"owners": []})
        job = jobs.claim(self.conn)
        self.conn.execute("UPDATE cog_jobs SET lease_until = '2000-01-01T00:00:00Z' WHERE id = ?", (job["id"],))
        self.assertEqual(jobs.claim(self.conn)["id"], job["id"])

    def test_release_does_not_spend_attempts(self):
        jobs.enqueue(self.conn, "embed", {"owners": []})
        for _ in range(jobs.MAX_ATTEMPTS + 2):
            job = jobs.claim(self.conn)
            self.assertIsNotNone(job)
            jobs.release(self.conn, job["id"])

    def test_failures_stop_after_max_attempts(self):
        jobs.enqueue(self.conn, "embed", {"owners": []})
        for _ in range(jobs.MAX_ATTEMPTS):
            jobs.fail(self.conn, jobs.claim(self.conn)["id"], "boom")
        self.assertIsNone(jobs.claim(self.conn))
        self.assertEqual(jobs.counts(self.conn).get("failed"), 1)
