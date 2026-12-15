from typing import Optional
from Agents.base_agent import BaseAgent
from execution.rangoli_generator import (
    is_rangoli_requirement,
    parse_rangoli_constraints,
)
from retrieval.rangoli_store import (
    RangoliVectorStore,
    format_blueprints_for_prompt,
    rangoli_store,
)
from schemas.state import ProjectState
from retrieval.vector_store import VectorStore, vector_store


class RetrievalAgent(BaseAgent):
    """
    RetrievalAgent retrieves relevant algorithmic patterns, data structures, and standard library
    guidelines from the FAISS-backed VectorStore using local semantic similarity search
    with zero external LLM cost.
    """

    def __init__(
        self,
        store: Optional[VectorStore] = None,
        rangoli_vector_store: Optional[RangoliVectorStore] = None,
    ):
        """
        Initialize the RetrievalAgent.

        Args:
            store: Optional VectorStore instance. Defaults to the global vector_store.
            rangoli_vector_store: Optional RangoliVectorStore instance for Rangoli prompts.
        """
        super().__init__(
            name="RetrievalAgent",
            description="Retrieves relevant documentation, library specs, algorithms, and coding patterns."
        )
        self.vector_store = store if store is not None else vector_store
        self.rangoli_store = rangoli_vector_store if rangoli_vector_store is not None else rangoli_store

    def run(self, state: ProjectState) -> ProjectState:
        """
        Execute the local retrieval pipeline:
        1. Formulates search query from user requirements and structured specs.
        2. Retrieves top-k relevant knowledge documents using FAISS semantic search.
        3. Populates state.retrieved_context with formatted reference material (zero LLM calls).

        Args:
            state: The current ProjectState.

        Returns:
            Updated ProjectState with retrieved_context, updated step count, and action history.
        """
        self.log("Retrieving relevant code examples and documentation...")

        # Construct search query from user problem requirements
        query = state.raw_requirement.strip()
        if state.structured_requirement and state.structured_requirement.summary:
            query = f"{query} {state.structured_requirement.summary.strip()}"

        # Route Rangoli prompts to the dedicated Rangoli FAISS blueprint store (0 LLM cost)
        if is_rangoli_requirement(state.raw_requirement):
            rc = parse_rangoli_constraints(state.raw_requirement)
            category = rc["category"]
            layout = rc["layout"]
            offset = rc["variant"] % 10
            blueprints = self.rangoli_store.search(
                query=query,
                top_k=3,
                category=category,
                layout=layout,
                diversity_offset=offset,
            )
            if not blueprints and layout:
                blueprints = self.rangoli_store.search(
                    query=query,
                    top_k=3,
                    category=category,
                    diversity_offset=offset,
                )
            if blueprints:
                state.retrieved_context = format_blueprints_for_prompt(blueprints)
                state.action_history.append(self.name)
                state.step_count += 1
                self.log(
                    f"Retrieved {len(blueprints)} Rangoli reference blueprints "
                    f"(category={category}) via local FAISS search."
                )
                return state

        # Retrieve matching documents from vector store
        retrieved_docs = self.vector_store.search(query, top_k=3)

        # Format retrieved knowledge base entries
        formatted_doc_entries = []
        for i, doc in enumerate(retrieved_docs, start=1):
            title = doc.get("title", "Untitled")
            category = doc.get("category", "General")
            content = doc.get("content", "")
            score = doc.get("score")
            score_str = f" [relevance: {score:.3f}]" if score is not None else ""
            formatted_doc_entries.append(f"[{i}] {title} ({category}){score_str}:\n{content}")

        formatted_docs = "\n\n".join(formatted_doc_entries)

        # Populate state directly from local FAISS retrieval (0 LLM cost)
        state.retrieved_context = (
            f"### Retrieved Reference Patterns\n{formatted_docs}"
            if formatted_docs
            else "No reference documents retrieved."
        )

        state.action_history.append(self.name)
        state.step_count += 1
        self.log(f"Retrieved {len(retrieved_docs)} reference documents via local FAISS search.")
        return state
