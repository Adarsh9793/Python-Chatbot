
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KNOWLEDGE_BASE = [
    {
        "q": "What is Python?",
        "a": "Python is a high-level, interpreted programming language known for its readability and versatility."
    },
    {
        "q": "What are Python's key features?",
        "a": "Python features include dynamic typing, automatic memory management, extensive standard libraries, and support for multiple programming paradigms."
    },
    {
        "q": "What is a variable in Python?",
        "a": "A **variable** is a named reference to a value, e.g., x = 10 assigns the integer 10 to the variable x."
    },
    {
        "q": "What are Python data types?",
        "a": "Common data types include **int**, **float**, **str**, **list**, **tuple**, **dict**, and **bool**."
    },
    {
        "q": "What is a tuple in Python?",
        "a": "A **tuple** is an immutable, ordered collection defined with parentheses, e.g., point = (1, 2)."
    },
    {
        "q": "What is the difference between mutable and immutable types?",
        "a": "**Mutable** types (like lists and dictionaries) can be changed after creation, while **immutable** types (like tuples and strings) cannot."
    },
    {
        "q": "What is a string in Python?",
        "a": "A **string** is a sequence of characters enclosed in single or double quotes, e.g., name = 'Alice'."  
    },
    {
        "q": "What is a set in Python?",
        "a": "A **set** is an unordered collection of unique elements defined with curly braces, e.g., colors = {'red', 'green', 'blue'}."
    },
    {
        "q": "What is a boolean in Python?",
        "a": "A **boolean** represents truth values: **True** or **False**, often used in conditional statements."
    },
    {
        "q": "What is a conditional statement in Python?",
        "a": "Conditional statements (if, elif, else) allow branching logic based on boolean expressions."
    },
    {
        "q": "What is a loop in Python?",
        "a": "Loops (for, while) allow repeated execution of code blocks. For example:\n\n```python\nfor i in range(5):\n    print(i)\n```"
    },
    {
        "q": "What is a list in Python?",
        "a": "A **list** is a mutable, ordered collection defined with square brackets, e.g., nums = [1, 2, 3]."
    },
    {
        "q": "What is the difference between a list and a tuple?",
        "a": "**Lists** ([]) are mutable (editable), whereas **tuples** (()) are immutable (fixed after creation) and faster."
    },
    {
        "q": "What is a dictionary in Python?",
        "a": "A **dictionary** stores key-value pairs using curly braces, e.g., user = {'name': 'Alex', 'age': 28}."
    },
    {
        "q": "How do you define a function in Python?",
        "a": "Use the `def` keyword:\n\n```python\ndef greet(name):\n    return f'Hello, {name}!'\n```"
    },
    {
        "q": "What is a list comprehension?",
        "a": "A concise syntax for creating lists from iterables:\n\n```python\nsquares = [x**2 for x in range(10)]\n```"
    },
    {
        "q": "What are decorators in Python?",
        "a": "Decorators wrap a function to extend its behavior without modifying its code, applied with @decorator_name."
    },
    {
        "q": "What are Python generators?",
        "a": "Generators use yield instead of return to produce values lazily one at a time, saving memory."
    },
    {
        "q": "How does exception handling work in Python?",
        "a": "Use `try` and `except` blocks:\n\n```python\ntry:\n    x = 10 / 0\nexcept ZeroDivisionError:\n    print('Cannot divide by zero')\n```"
    },
]


class PythonQABot:
    def __init__(self, kb=KNOWLEDGE_BASE):

        seen = set()
        self.kb = []
        for item in kb:
            key = self.normalize_text(item["q"])
            if key not in seen:
                seen.add(key)
                self.kb.append(item)

        self.questions = [item["q"] for item in self.kb]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(
            [self.normalize_text(question) for question in self.questions]
        )

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self.char_tfidf_matrix = self.char_vectorizer.fit_transform(
            [self.normalize_text(question) for question in self.questions]
        )

    @staticmethod
    def normalize_text(text: str) -> str:
        text = (text or "").lower()
        text = text.replace("python's", "python")
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        replacements = {
            r"\barrays?\b": "list",
            r"\bmaps?\b": "dictionary",
            r"\bhash(?:es)?\b": "dictionary",
            r"\berror(?:s)?\b": "exception",
            r"\bhandling\b": "exception handling",
            r"\btry catch\b": "exception",
            r"\bfunctions?\b": "function",
            r"\bvariables?\b": "variable",
            r"\bstrings?\b": "string",
            r"\bbooleans?\b": "boolean",
            r"\bbools?\b": "boolean",
            r"\bsets?\b": "set",
            r"\btuples?\b": "tuple",
            r"\blists?\b": "list",
            r"\bdictionaries?\b": "dictionary",
            r"\bloops?\b": "loop",
            r"\bifs?\b": "conditional",
            r"\bdecorator(?:s)?\b": "decorator",
            r"\bgenerator(?:s)?\b": "generator",
        }
        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text)
        return text

    def get_response(self, user_query: str, threshold: float = 0.25) -> str:
        normalized_query = self.normalize_text(user_query)
        if not normalized_query:
            return "Please enter a Python question."

        query_vec = self.vectorizer.transform([normalized_query])
        word_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        char_query_vec = self.char_vectorizer.transform([normalized_query])
        char_scores = cosine_similarity(
            char_query_vec, self.char_tfidf_matrix
        ).flatten()

        similarities = (0.70 * word_scores) + (0.30 * char_scores)
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        if best_score >= threshold:
            return self.kb[best_idx]["a"]
        return (
            "I don't have an answer for that yet. Try asking about **lists**, **tuples**, "
            "**dictionaries**, **functions**, **decorators**, **generators**, or **exceptions**."
        )