import evaluate_rag as evaluation

evaluation.groups = {

    "Regulation": [

        "What is the minimum percentage of credits that a student must earn at GITAM itself?",

        "What happens if a student fails to earn sufficient credits for promotion?",

        "Can a student receive a degree without completing non-credit courses?",

        "What additional conditions must be satisfied apart from earning the required degree credits?"
    ],

    "Syllabus": [

        "How many programme elective credits are required for B.Tech CSE AI and ML 2025-26?",

        "What is the distribution of credits across course categories for the 2025-26 AIML curriculum?",

        "How many credits are allocated to faculty core courses in the 2025-26 AIML syllabus?",

        "What is the difference between standard programme core and track programme core credits in CSE?"
    ],

    "Calendar": [

        "When do senior students start even semester classes in 2025-26?",

        "When do first-year students finish even semester classes in 2026-27?",

        "When does the odd semester classwork end for senior students in 2025-26?"
    ],

    "Timetable": [

        "When is 24CSEN2031?",

        "Which exams are scheduled on 29-04-2026?",

        "When is MATH2621?"
    ],

    "Supplementary": [

        "What was the last date to submit applications for March 2026 supplementary examinations?",

        "When was the detailed timetable scheduled to be released for March 2026 supplementary examinations?",

        "Are passed-out students subject to the eight-course registration limit for June 2026 supplementary examinations?"
    ],

    "Unrelated": [

        "Who won the FIFA World Cup in 2022?",

        "How can I make a chocolate cake at home?",

        "What is the distance between Earth and the Sun?"
    ]
}

if __name__ == "__main__":

    print("\n" + "=" * 65)
    print("GITAM KNOWLEDGE ASSISTANT")
    print("UNSEEN QUESTION EVALUATION")
    print("=" * 65)

    evaluation.run()
