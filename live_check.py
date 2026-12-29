"""Repeat five known paraphrases against the local application. Review citations manually."""

import evaluate_rag as evaluation

if __name__ == "__main__":
    evaluation.groups = {
        "Paraphrase": [
            "How many credits should I earn to graduate from B.Tech?",
            "Can I graduate with a CGPA of 4.5?",
            "When will classes begin for freshers in the odd semester of 2026-27?",
            "On which date is the E-Commerce examination scheduled in April 2026?",
            "How many theory subjects can a current CSE student register for in the June 2026 supplementary examinations?",
        ]
    }
    evaluation.run()
