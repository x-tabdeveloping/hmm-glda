"""Implementation of the model in the Turftopic API"""

import random
from functools import partial
from typing import Literal, Optional, Union

import jax
import numpy as np
from rich.console import Console
from sklearn.feature_extraction.text import CountVectorizer
from turftopic.base import Encoder
from turftopic.feature_importance import (combined_lexical_semantic, ctf_idf,
                                          fighting_words, npmi, soft_ctf_idf)
from turftopic.late import LateModel, Offsets, RaggedArray
from turftopic.spans.base import SpanExtractor
from turftopic.utils import safe_binarize
from turftopic.vectorizers.default import default_vectorizer

from .blocked_gibbs import blocked_gibbs_sampler
from .collapsed_gibbs import (collapsed_gibbs_sampler,
                              log_comp_posterior_predictive)


def component_loglikelihood(x, params):
    ll = np.array(jax.vmap(partial(log_comp_posterior_predictive, params=params))(x))
    return ll.T / ll.sum(axis=1)


FEATURE_IMPORTANCE_METHODS = {
    "soft-c-tf-idf": soft_ctf_idf,
    "c-tf-idf": ctf_idf,
    "fighting-words": fighting_words,
    "npmi": partial(npmi, smoothing=2),
    "lexical-semantic": partial(combined_lexical_semantic, smoothing=2),
    "component-loglikelihood": component_loglikelihood,
}
FeatureImportance = Literal[
    "soft-c-tf-idf",
    "c-tf-idf",
    "npmi",
    "fighting-words",
    "lexical-semantic",
    "component-loglikelihood",
]


class HMM_GLDA(LateModel):
    """

    Parameters
    ----------
    n_components: int
        Number of topics.
    encoder: str or SentenceTransformer
        Model to encode documents/terms, all-MiniLM-L6-v2 is the default.
    vectorizer: CountVectorizer, default None
        Vectorizer used for term extraction.
        Can be used to prune or filter the vocabulary.
    random_state: int, default None
        Random state to use so that results are exactly reproducible.
    n_iter: int, default 25
        Number of iterations to run with the EM algorithm.
    span_extractor: SpanExtractor, default "sentence"
        Object that extracts arbitrary spans from a piece of text.
        These spans will then be used to pool token embeddings.
        This could for instance be a SentenceSeparator.
    include_edge_tokens: bool, default True
        Indicates whether the tokens on the edges of spans (ones that go over the span boundary)
        should be included in the span embedding.
        Ignored when not using a span extractor.
    window_size: int, default None
        Size of the sliding window to average tokens over.
        If None, documents will be represented at a token level.
    step_size: int, default None
        Step size of the window.
        If (step_size == None) or (step_size == window_size), then windows are separate.
        If step_size < window_size, windows will overlap.
        If step_size > window_size, there will be gaps between the windows.
        In this case, we throw a warning, as this is probably unintended behaviour.
    pooling: Callable, default None
        Indicates whether and how to pool document-topic matrices.
        If None, multi-vector topic proportions are returned in a ragged array.
        If Callable, multiple vectors are averaged with the callable in each document.
        You could for example take the mean by specifying `pooling=np.nanmean`.
    feature_importance: FeatureImportance, default 'component-loglikelihood'
        Feature importance method to use.
    trf_kwargs: dict, default None
        Keyword arguments to apply when loading the Encoder model.
    encode_kwargs: dict, default None
        Keyword arguments to apply encoding documents with the encoder.

    """

    def __init__(
        self,
        n_components: int,
        encoder: Union[Encoder, str] = "sentence-transformers/all-MiniLM-L6-v2",
        alpha=2.0,
        kappa=0.1,
        cov_scale=0.1,
        init_method: Literal["random", "kmeans"] = "kmeans",
        inference_algorithm: Literal[
            "collapsed_gibbs", "blocked_gibbs"
        ] = "collapsed_gibbs",
        vectorizer: Optional[CountVectorizer] = None,
        random_state: Optional[int] = None,
        n_iter: int = 25,
        span_extractor: SpanExtractor | Literal["sentence"] | None = "sentence",
        include_edge_tokens: bool = True,
        window_size: Optional[int] = None,
        step_size: Optional[int] = None,
        pooling=None,
        feature_importance: FeatureImportance = "component-loglikelihood",
        trf_kwargs=None,
        encode_kwargs=None,
    ):
        self.alpha = alpha
        self.kappa = kappa
        self.cov_scale = cov_scale
        self.init_method = init_method
        self.n_components = n_components
        self.encoder = encoder
        self.encode_kwargs = encode_kwargs
        self.trf_kwargs = trf_kwargs
        self.random_state = random_state
        self.window_size = window_size
        self.span_extractor = span_extractor
        self.include_edge_tokens = include_edge_tokens
        self.n_iter = n_iter
        self.inference_algorithm = inference_algorithm
        self.step_size = step_size
        self.pooling = pooling
        self.load_encoder()
        if vectorizer is None:
            self.vectorizer = default_vectorizer()
        else:
            self.vectorizer = vectorizer
        if feature_importance not in FEATURE_IMPORTANCE_METHODS:
            valid = list(FEATURE_IMPORTANCE_METHODS.keys())
            raise ValueError(
                f"{feature_importance} not in list of valid feature importance methods: {valid}"
            )
        self.feature_importance = feature_importance

    @property
    def topic_embeddings(self):
        return np.array(self.params_["mu_k"])

    def estimate_components(
        self,
        feature_importance: Optional[FeatureImportance] = None,
        doc_topic_matrix=None,
        doc_term_matrix=None,
    ) -> np.ndarray:
        feature_importance = feature_importance or self.feature_importance
        imp_fn = FEATURE_IMPORTANCE_METHODS[feature_importance]
        doc_topic_matrix = (
            doc_topic_matrix if doc_topic_matrix is not None else self.doc_topic_matrix
        )
        doc_term_matrix = (
            doc_term_matrix if doc_term_matrix is not None else self.doc_term_matrix
        )
        if feature_importance not in ["lexical-semantic", "component-loglikelihood"]:
            self.components_ = imp_fn(doc_topic_matrix, doc_term_matrix)
            return self.components_
        vocab = self.get_vocab()
        if getattr(self, "vocab_embeddings", None) is None or (
            self.vocab_embeddings.shape[0] != vocab.shape[0]
        ):
            self.vocab_embeddings = self.encode_vocabulary_items(vocab)
        if feature_importance == "component-loglikelihood":
            imp_fn = lambda doc_topic_matrix, doc_term_matrix, topic_embeddings, vocab_embeddings: component_loglikelihood(
                vocab_embeddings, self.params_
            )
        self.components_ = imp_fn(
            doc_topic_matrix,
            doc_term_matrix,
            self.topic_embeddings,
            self.vocab_embeddings,
        )
        return self.components_

    def fit_predict(
        self,
        raw_documents,
        y=None,
        embeddings: Optional[list[np.ndarray]] = None,
        offsets: Optional[Offsets] = None,
    ) -> RaggedArray | np.ndarray:
        console = Console()
        with console.status("Fitting model") as status:
            if (embeddings is None) or (offsets is None):
                status.update("Encoding documents")
                embeddings, offsets = self.encode_late(raw_documents)
                console.log("Documents encoded.")
            self.embeddings = embeddings
            flat_embeddings, lengths = self.flatten_repr(self.embeddings)
            n_dims = flat_embeddings.shape[1]
            self.prior_ = dict(
                alpha_0=self.alpha,
                lam_0=self.kappa,
                cov_0=self.cov_scale * np.eye(n_dims),
                nu_0=n_dims,
                mu_0=np.mean(flat_embeddings, axis=0),
            )
            status.update("Extracting terms.")
            ragged_dtm = self.ragged_vectorize(
                raw_documents, offsets=offsets, train_vectorizer=True
            )
            console.log("Term extraction done.")
            status.update(
                "Fitting model using the {} Gibbs sampler.".format(
                    self.inference_algorithm.removesuffix("_gibbs")
                )
            )
            seed = (
                self.random_state
                if self.random_state is not None
                else random.randint(0, 10_000)
            )
            if self.inference_algorithm == "collapsed_gibbs":
                params, z, self.history_ = collapsed_gibbs_sampler(
                    self.embeddings,
                    self.n_components,
                    self.prior_,
                    self.n_iter,
                    self.init_method,
                    seed,
                )
            elif self.inference_algorithm == "blocked_gibbs":
                params, z, self.history_ = blocked_gibbs_sampler(
                    self.embeddings,
                    self.n_components,
                    self.prior_,
                    self.n_iter,
                    self.init_method,
                    seed,
                )
            else:
                raise ValueError(
                    "inference_algorithm has to be collapsed_gibbs or blocked_gibbs"
                )
            self.z_ = np.array(z)
            self.params_ = {key: np.array(val) for key, val in params.items()}
            self.labels_ = [np.array(a) for a in self.unflatten_repr(z, lengths)]
            console.log("Model fitted.")
            status.update("Estimating term importances.")
            flat_dtm, _ = self.flatten_repr(ragged_dtm)
            self.estimate_components(
                doc_topic_matrix=safe_binarize(z, np.arange(self.n_components)),
                doc_term_matrix=flat_dtm,
            )
            console.log("Model fitting done.")
        return self.labels_

    def fit_transform(
        self,
        raw_documents,
        y=None,
        embeddings: Optional[list[np.ndarray]] = None,
        offsets: Optional[Offsets] = None,
    ):
        # TODO implement with backward-forward algo
        self.fit_predict(raw_documents, y, embeddings, offsets)
        flat_labels, lengths = self.flatten_repr(self.labels_)
        return self.unflatten_repr(
            safe_binarize(flat_labels, np.arange(self.n_components)), lengths
        )
