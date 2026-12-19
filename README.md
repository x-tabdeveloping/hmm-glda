# hmm-glda

HMM-Gaussian-LDA model.

## Usage

Turftopic and JAX are the only dependencies:

```bash
pip install jax turftopic
```

The model is implemented using Turftopic's API in the repository with two different sampling schemes.
To use it, clone the repo and in the repo's directory, you can import and use the model like so:

```python
from sklearn.datasets import fetch_20newsgroups
from turftopic.late import LateSentenceTransformer

from model import HMM_GLDA

corpus = fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes"),
    categories=["alt.atheism"],
).data

model = HMM_GLDA(
    10,
    init_method="kmeans", # Can also be random
    inference_algorithm="blocked_gibbs",
    encoder=LateSentenceTransformer("all-MiniLM-L6-v2"),
    encode_kwargs=dict(show_progress_bar=True),
    n_iter=100, # This is the maximum number of iterations
)
embeddings, offsets = model.encode_late(corpus)
model.fit(corpus, embeddings=embeddings, offsets=offsets)

model.print_topics()
```

| Topic ID | Highest Ranking |
| - | - |
| 0 | fallacy, debate, deny, convince, arguing, argument, argue, discussion, ignore, discussions |
| 1 | murder, killing, punishment, death, killed, crime, kill, cruel, justice, died |
| 2 | member, followed, library, members, used, deleted, posts, section, access, address |
| 3 | creation, existence, universe, evolution, notion, scientific, science, nature, matter, theory |
| 4 | atheism, atheist, atheists, beliefs, belief, theology, religious, faith, religions, believers |
| 5 | biblical, bible, theology, verses, revelation, christianity, christians, prophet, jesus, faith |
| 6 | morality, morals, moral, morally, immoral, behaviour, behavior, society, homosexuality, societies |
| 7 | qur, islamic, quran, islam, muslim, muslims, allah, arabia, prophet, saudi |
| 8 | beauchaine, manhattan, special, state, perfect, states, queens, edu, note, ah |
| 9 | military, war, saudi, arabia, lis, blew, thank, attack, countries, navy |

You can access the model's predictions for each span in the documents under the `model.labels_` property, which will be a ragged array in the same format as `embeddings`.
