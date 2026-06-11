from sentence_transformers import SentenceTransformer
import numpy as np
import ollama

DOCUMENT = """
Honeybees communicate the location of food through a "waggle dance." The
angle of the dance tells other bees which direction to fly relative to the
sun, and how long the dance lasts signals how far away the food is.

The Moon is slowly drifting away from Earth, at about 3.8 centimeters per
year. This is caused by tidal interactions between the two bodies.

An octopus has three hearts. Two pump blood through the gills, and the
third pumps it through the rest of the body. The main heart stops beating
when the octopus swims, which is why they often prefer to crawl.
"""

chunks = [c.strip() for c in DOCUMENT.split("\n\n") if c.strip()]

print(f"Got {len(chunks)} chunks:\n")
for i,  chunk in enumerate(chunks):
    print(f"--- chunk {i} ---")
    print(chunk)

model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_vectors = model.encode(chunks)

print(f"We have {len(chunk_vectors)} vectors, one per chunk.\n")
print(f"The first chunk is:\n{chunks[0]}\n")
print(f"Its vector has {len(chunk_vectors[0])} numbers in it.")
print(f"Here are the first 10 of them:\n{chunk_vectors[0][:10]}")

sentence_a = "The cat sat on the mat."
sentence_b = "A kitten rested on the rug."
sentence_c = "Quarterly tax filings are due in April."

vectors = model.encode([sentence_a, sentence_b, sentence_c])

def similarity(v1   , v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

print(f"A vs B (both about a pet resting): {similarity(vectors[0], vectors[1]):.3f}")
print(f"A vs C (pet resting vs taxes):     {similarity(vectors[0], vectors[2]):.3f}")
print(f"B vs C (taxes vs pet resting):     {similarity(vectors[1], vectors[2]):.3f}")

print(f"Similarity between 'honey bees dance' and 'moon earth drift': {similarity(chunk_vectors[0], chunk_vectors[1])}")
print(f"Similarity between 'honey bees dance' and 'octopus three hearts': {similarity(chunk_vectors[0], chunk_vectors[2])}")
print(f"Similarity between 'moon earth drift' and 'octopus three hearts': {similarity(chunk_vectors[1], chunk_vectors[2])}")

def retrieve(question, k=2):
    question_vector = model.encode([question])[0]

    scored = []
    for i, chunk_vector in enumerate(chunk_vectors):
        score = similarity(question_vector, chunk_vector)
        scored.append((score, chunks[i]))

    scored.sort(reverse=True)

    return scored[:k]


question = "Why do octopuses crawl instead of swim?"
results = retrieve(question)

print(f"\n\nQuestion: {question}\n")
for score, chunk in results:
    print(f"[score {score:.3f}] {chunk}\n")



def answer(question, k=2):
    results = retrieve(question, k)

    context = "\n\n".join(chunk for _, chunk in results)

    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer isn't in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
    )

    return response["message"]["content"]


question = "Why do octopuses crawl instead of swim?"
print(f"Question: {question}\n")
print(answer(question))