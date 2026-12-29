"""Standalone regression checks using synthetic records. No DB or model downloads."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

if __name__ != "__main__":
    raise SystemExit("Run this file directly in a separate Python process.")

modules = {
    name: MagicMock()
    for name in ("chromadb", "langchain_ollama", "rank_bm25", "sentence_transformers")
}
sys.modules.update(modules)
with patch.object(Path, "exists", return_value=True):
    from src.retrieval import rag, retriever as rt
    from src.retrieval.settings import VALIDATION_MESSAGE
    import evaluate_rag as ev

rag.SHOW_PERFORMANCE = False


def data(texts, source, **kwargs):
    return dict(
        documents=texts,
        metadatas=[dict(source=source, page=1, **kwargs) for _ in texts],
    )


def exam_rows():
    return [
        dict(
            source=f"cse_sessional_exam_timetable_april_2026_sem_{s}.pdf",
            course_code=c,
            course=name,
            session=t,
            page=p,
            exam_date=d + "-04-2026",
        )
        for s, c, name, t, p, d in [
            ("ii_viii", "CSEN2151", "E-Commerce", "AN", 1, "22"),
            ("iv_vi", "CSEN2151", "E-Commerce", "FN", 4, "28"),
            ("iv_vi", "MATH2621", "Complex Analysis", "FN", 2, "30"),
        ]
    ]


class Regression(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        rt.COLLECTIONS = {"academic": self.db, "timetable": MagicMock()}
        rt.COLLECTIONS["timetable"].get.return_value = {"metadatas": exam_rows()}
        rag.generate_cached_answer.cache_clear()
        rag.llm.invoke.side_effect = AssertionError("Unexpected generation")

    def test_names(self):
        answer, sources = rag.generate_answer(
            "On which date is the E-Commerce examination scheduled in April 2026?"
        )
        self.assertIn("22-04-2026", answer)
        self.assertIn("28-04-2026", answer)
        self.assertEqual(len(sources), 2)

    def test_course(self):
        self.assertEqual(len(rag.generate_answer("When is CSEN2151?")[1]), 2)

    def test_dates(self):
        for q, day in zip(ev.groups["Timetable"], ["22 April", "30 April", "CSEN2151"]):
            self.assertIn(day, rag.generate_answer(q)[0])

    def test_student(self):
        self.assertEqual(
            rag.generate_answer("When is my next exam?")[0], rag.STUDENT_ACCESS_MESSAGE
        )

    def test_calendar(self):
        self.db.get.return_value = data(
            [
                "FIRST YEARS (UG&PG) - ODD SEMESTER\n21 Registration 27 Commencement of Class Work\n07 Even sem Commencement of Class Work"
            ],
            "academic_calendar_2026_27_first_year_odd.pdf",
            month="July",
            year=2026,
            academic_year="2026-27",
        )
        for q in (
            ev.groups["Calendar"][2],
            "When will classes begin for freshers in the odd semester of 2026-27?",
            "When does classwork start for first year students in odd semester 2026-27?",
        ):
            self.assertIn("27 July 2026", rag.generate_answer(q)[0])

    def test_conflict(self):
        self.db.get.return_value = data(
            [
                "FIRST YEARS (UG&PG) - ODD SEMESTER\n27 Commencement of Class Work\n28 Commencement of Class Work"
            ],
            "academic_calendar_2026_27_first_year_odd.pdf",
            month="July",
            year=2026,
            academic_year="2026-27",
        )
        self.assertEqual(
            rag.generate_answer(ev.groups["Calendar"][2])[0], VALIDATION_MESSAGE
        )

    def test_limit(self):
        q = "How many theory subjects can a current CSE student register for in the June 2026 supplementary examinations?"
        self.db.get.return_value = data(
            [
                "maximum of eight (8) theory courses, excluding Continuous Evaluation (CE) courses. However. this course limit does",
                "not apply to the passed out students.",
            ],
            rt.supplementary_source(q),
        )
        a = rag.generate_answer(q)[0]
        self.assertIn("8 theory", a)
        self.assertIn("excluding", a)
        self.assertIn("passed-out", a)

    def test_fee(self):
        q = "What is the examination fee for March 2026 supplementary examinations?"
        self.db.get.return_value = data(
            ["Examination fee : Rs.1200/- for each course."], rt.supplementary_source(q)
        )
        self.assertIn("1200 per course", rag.generate_answer(q)[0])

    def test_credit(self):
        q = "How many credits should I earn to graduate from B.Tech?"
        with patch.object(
            rag,
            "retrieve",
            return_value=dict(
                documents=[["160 credits for a four-year undergraduate programme"]],
                metadatas=[
                    [dict(source="reg.pdf", document_type="regulation", page=21)]
                ],
            ),
        ):
            self.assertIn("160", rag.generate_answer(q)[0])

    def test_cache(self):
        for _ in range(2):
            rag.generate_answer("When is CSEN2151?")
        self.assertEqual(rag.generate_cached_answer.cache_info().hits, 1)

    def test_unknown(self):
        self.assertIsNone(rag.calendar_answer("When will classes begin?"))
        self.assertIsNone(
            rag.sessional_lookup("When is the E-Commerce exam in May 2026?", exam_rows)
        )

    def test_grounding(self):
        with self.assertRaises(ValueError):
            rag.validate_evidence(
                [dict(source_id=1, quote="999 credits")], ["160 credits"], [{}]
            )
        self.assertFalse(
            rag.validate_numbers(
                "999 credits", [dict(quote="160 credits", metadata={})], "general"
            )
        )

    def test_llm_retry(self):
        from types import SimpleNamespace

        responses = [
            SimpleNamespace(content="invalid"),
            SimpleNamespace(
                content='{"answer":"No, the minimum CGPA is 5.0.","evidence":[{"source_id":1,"quote":"minimum CGPA of 5.0"}]}'
            ),
        ]
        with patch.object(rag, "llm") as llm, patch.object(
            rag,
            "retrieve",
            return_value=dict(
                documents=[["minimum CGPA of 5.0"]],
                metadatas=[[dict(source="reg.pdf", page=29)]],
            ),
        ):
            llm.invoke.side_effect = responses
            ans, refs = rag.generate_answer("Can I graduate with a CGPA of 4.5?")
            self.assertIn("5.0", ans)
            self.assertEqual(refs[0]["page"], 29)
            self.assertEqual(llm.invoke.call_count, 2)

    def test_scope(self):
        with patch.object(
            rag,
            "retrieve",
            return_value=dict(
                documents=[["unrelated"]],
                metadatas=[[{}]],
                best_semantic_score=0.2,
                best_bm25_score=0,
            ),
        ):
            self.assertEqual(
                rag.generate_answer("Who is the president of Mars?")[0],
                rag.FALLBACK_MESSAGE,
            )

    def test_supplementary(self):
        q = "When do March 2026 supplementary examinations begin?"
        self.db.get.return_value = data(
            ["Exams will commence from 02-03-2026."], rt.supplementary_source(q)
        )
        self.assertIn("02 March 2026", rag.generate_answer(q)[0])

    def test_ambiguous(self):
        self.assertIsNone(
            rag.calendar_answer(
                "When do first-year odd and even semester classes start in 2026-27?"
            )
        )


unittest.main(verbosity=2)
