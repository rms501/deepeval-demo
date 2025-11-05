import ollama
from deepeval.evaluate import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase

golden_dataset = [
    "In 1901 the Baltimore Orioles originally began as the Milwaukee Brewers, playing in Milwaukee, Wisconsin.",
    "In 1902 the Baltimore Orioles became the St. Louis Browns, playing in St. Louis, Missouri.",
    "In 1954 the Baltimore Orioles moved to Baltimore, Maryland and officially became the Orioles."
    "The Baltimore Orioles have won three World Series titles, all while calling the city of Baltimore home.",
    "The Baltimore Orioles' first World Series victory came in 1966, they eliminated the Los Angeles Dodgers in four games.",
    "The Baltimore Orioles' second World Series victory came in 1970, they eliminated the Cincinnati Reds in five games.",
    "The Baltimore Orioles' third World Series victory came in 1983, they eliminated the Philadelphia Phillies in five games.",
    "The most notable Baltimore Orioles in the MLB hall of fame are Cal Ripken Jr., Brooks Robinson, Jim Palmer, Eddie Murray, Frank Robinson, and Earl Weaver.",
    "The Baltimore Orioles current play in the American League East division.",
    "The Baltimore Orioles’ team colors are black, orange, and white. Inspired by the state bird of Maryland.",
    "Their mascot is 'The Oriole Bird', first appeared April 6, 1979.",
    "The Baltimore Orioles originally played at Memorial Stadium (1954–1991).",
    "Since 1992, the Baltimore Orioles play at Oriole Park at Camden Yards.",
    "The Baltimore Orioles are currently owned by David Rubenstein, their previous owners included Jerry Hoffberger, Edward Bennett Williams, Eli Jacobs, and Peter Angelos.",
    "The Baltimore Orioles current manager is Craig Albernaz."
]

eval_definition = {
    "name": "Orioles Facts Assessment",
    "steps": [
        """You are an expert MLB historian focused on the Baltimore Orioles. Your task is to audit the 'actual output' for
        factual contradictions against the facts provided in the 'expected output' array. Omissions of facts are permissible
        and do not reduce the score. The final score must reflect the accuracy of the facts stated in the 'actual output'.
        The score must be a decimal value between 0.0 and 1.0.""",
        """1. INITIALIZE TWO COUNTERS: 'Contradiction_Count' = 0 and 'Mentioned_Fact_Count' = 0.""",
        """2. AUDIT FOR CONTRADICTIONS: Iterate through every distinct sentence or claim in the 'actual output'. For each claim,
        check it against all 15 facts in the 'expected output' array. If a claim **directly contradicts** any fact in the
        array (e.g., states 4 World Series titles when the array says 3), increment 'Contradiction_Count'.""",
        """3. AUDIT FOR MENTIONED FACTS: Now, iterate through the 15-fact 'expected output' array. For each fact in the array,
        check if the 'actual output' mentioned, addressed, or implied that specific fact (correctly or incorrectly). If
        the fact was mentioned in any way, increment 'Mentioned_Fact_Count'.""",
        """4. HANDLE NO MENTIONED FACTS: If 'Mentioned_Fact_Count' is 0, the score is 0.0 (the model said nothing relevant).""",
        """5. CALCULATE FINAL SCORE: Calculate the final score using the formula: Score = 1.0 - (Contradiction_Count / Mentioned_Fact_Count).
        This formula ensures omissions are forgiven, but contradictions are heavily penalized based on the total number
        of facts the model chose to address."""
    ],
    "params": [
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT
    ]
}

def test_orioles_facts(ollama_judge_model):
    sut_input = {
        "role": "user",
        "content": "Tell me about the history of the Major League Baseball franchise, the Baltimore Orioles."
    }
    sut_output = ollama.chat(
        model="phi3",
        messages=[sut_input]
    )

    test_case = LLMTestCase(
        input=sut_input["content"],
        actual_output=sut_output['message']['content'],
        expected_output=" ".join(golden_dataset)
    )

    g_eval = GEval(
        name=eval_definition["name"],
        evaluation_steps=eval_definition["steps"],
        evaluation_params=eval_definition["params"],
        model=ollama_judge_model
    )

    assert_test(test_case, [g_eval])