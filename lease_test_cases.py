"""
Retrieval/RAG test set for the six Northstar documents:
company_overview, pet_policy, maintenance_policy,
lease_terms, rent_and_payments, community_rules.

Each entry: (question, acceptable_sources, answerable, kind)

question           What the tenant types.
acceptable_sources Files that contain (or are closely tied to) the answer.
                   If a question genuinely overlaps several documents, list
                   them all: retrieval passes if the top result is any of them.
                   Empty tuple () = the knowledge base has nothing relevant.
answerable         True if the documents actually contain the answer.
                   False = Qwen should say the documentation doesn't specify it.
                   (Retrieval is still checked for not_covered questions, since
                   the right document should come up. The refusal itself is
                   tested later, in rag.py.)
kind               direct        wording close to the document
                   paraphrase    same meaning, different words
                   casual        short or informal, like a real tenant
                   overlap       answer is shared by several documents
                   not_covered   related to a document, but the answer isn't there
                   out_of_scope  unrelated to the knowledge base
"""

# Sources will be in tuples. There can be one, multiple, or none
company = "company_overview.txt"
pets = "pet_policy.txt"
maintenance = "maintenance_policy.txt"
lease = "lease_terms.txt"
rent = "rent_and_payments.txt"
rules = "community_rules.txt"

test_cases = [
    # --- rent_and_payments ---
    ("What is the grace period for paying rent?", (rent,), True, "direct"),
    ("Can I pay my rent with cash?", (rent,), True, "direct"),
    ("What happens if my rent check bounces?", (rent,), True, "paraphrase"),
    ("Who pays for water and trash?", (rent,), True, "direct"),
    ("I can't make rent this month", (rent,), True, "casual"),

    # --- lease_terms ---
    ("How much notice do I need to give before moving out?", (lease,), True, "direct"),
    ("When do I get my security deposit back?", (lease,), True, "direct"),
    ("Can I sublet my apartment?", (lease,), True, "direct"),
    ("Do I need renters insurance?", (lease,), True, "direct"),
    ("What if I need to leave before my lease is up?", (lease,), True, "paraphrase"),
    ("My lease is ending soon, what are my options?", (lease,), True, "paraphrase"),
    ("Can I rent out my place on Airbnb?", (lease,), True, "paraphrase"),
    ("Can I paint the walls?", (lease,), True, "casual"),

    # --- community_rules ---
    ("What time do quiet hours start?", (rules,), True, "direct"),
    ("How long can a friend stay with me?", (rules,), True, "paraphrase"),
    ("Where do my visitors park?", (rules,), True, "paraphrase"),
    ("Can I use a charcoal grill on my balcony?", (rules,), True, "direct"),
    ("Can I vape inside?", (rules,), True, "casual"),
    ("Where do I leave my old couch?", (rules,), True, "casual"),
    ("Where do I pick up my packages?", (rules,), True, "paraphrase"),

    # --- pet_policy ---
    ("Can I get a dog?", (pets,), True, "casual"),
    ("How much is the pet deposit?", (pets,), True, "direct"),
    ("Do service animals have to pay pet fees?", (pets,), True, "direct"),
    ("I got a cat and didn't tell anyone", (pets,), True, "casual"),

    # --- maintenance_policy ---
    ("How do I report a leaking pipe?", (maintenance,), True, "direct"),
    ("There is mold here", (maintenance,), True, "casual"),
    ("I smell gas", (maintenance,), True, "casual"),
    ("My heat isn't working", (maintenance,), True, "casual"),
    ("There are roaches in my kitchen", (maintenance,), True, "casual"),

    # --- company_overview ---
    ("What are your office hours?", (company,), True, "direct"),
    ("How do I contact the company?", (company,), True, "direct"),
    ("I forgot my portal password", (company,), True, "casual"),
    ("How do I apply to rent an apartment?", (company,), True, "paraphrase"),

    # --- overlap: several documents share the answer ---
    ("My neighbor's dog barks all night", (rules, pets), True, "overlap"),
    ("I'm locked out at midnight", (maintenance, rent), True, "overlap"),
    ("Can management come into my apartment without telling me?", (lease, maintenance), True, "overlap"),
    ("Who pays if I damage something in my apartment?", (maintenance, rent, lease), True, "overlap"),
    ("What fees could I be charged?", (rent, pets, maintenance), True, "overlap"),
    ("Will I lose my deposit if my pet damages the floor?", (pets, lease), True, "overlap"),
    ("Who do I call in an emergency?", (company, maintenance), True, "overlap"),
    ("How can I reach someone on a weekend?", (company, maintenance), True, "overlap"),
    ("Can I use my security deposit as my last month's rent?", (lease, rent), True, "overlap"),

    # --- not_covered: right topic, answer not in the documents ---
    ("How much is the application fee?", (company,), False, "not_covered"),
    ("Are pit bulls allowed?", (pets,), False, "not_covered"),
    ("How many pets can I have?", (pets,), False, "not_covered"),
    ("Is there a swimming pool?", (rules,), False, "not_covered"),
    ("Can I install my own washing machine?", (lease,), False, "not_covered"),

    # --- out_of_scope ---
    ("What's the weather like today?", (), False, "out_of_scope"),
    ("Tell me a joke.", (), False, "out_of_scope"),
    ("How do I cook pasta?", (), False, "out_of_scope"),
    ("What is the capital of France?", (), False, "out_of_scope"),
    ("Can you recommend a good restaurant nearby?", (), False, "out_of_scope"),
    ("How do I reset my Wi-Fi router?", (), False, "out_of_scope"),
]