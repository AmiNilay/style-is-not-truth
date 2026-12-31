"""Protect the free LLM quota: a daily budget and saved answers, shared by all visitors."""
import hashlib
import threading
from datetime import date


class SharedChecks:
    """Kept in memory, so it starts again if the app restarts."""

    def __init__(self, daily_limit: int, max_saved: int = 200, today=date.today):
        self.daily_limit, self.max_saved, self.today = daily_limit, max_saved, today
        self.day, self.used, self.saved = None, 0, {}
        self.lock = threading.Lock()  # visitors run in separate threads

    @staticmethod
    def _key(article: str) -> str:
        return hashlib.sha256(" ".join(article.split()).encode()).hexdigest()

    def _new_day(self):
        if self.day != self.today():
            self.day, self.used, self.saved = self.today(), 0, {}

    def get(self, article: str):
        with self.lock:
            self._new_day()
            return self.saved.get(self._key(article))

    def take(self) -> bool:
        """Use one check from today's budget, if any is left."""
        with self.lock:
            self._new_day()
            if self.used >= self.daily_limit:
                return False
            self.used += 1
            return True

    def refund(self):
        """Give a check back when it failed."""
        with self.lock:
            self._new_day()
            self.used = max(0, self.used - 1)

    def save(self, article: str, results: list):
        with self.lock:
            self._new_day()
            if len(self.saved) < self.max_saved:
                self.saved[self._key(article)] = results
