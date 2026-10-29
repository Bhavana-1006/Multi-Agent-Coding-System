from typing import Optional
from Agents.base_agent import BaseAgent
from schemas.state import ProjectState
from retrieval.vector_store import VectorStore, vector_store
from llm.client import generate


class RetrievalAgent(BaseAgent):
    """
    RetrievalAgent retrieves relevant algorithmic patterns, data structures, and standard library
    guidelines from the FAISS-backed VectorStore using semantic similarity, then uses an LLM
    to synthesize tailored implementation advice and edge-case reminders for downstream agents.
    """

    def __init__(self, store: Optional[VectorStore] = None):
        """
        Initialize the RetrievalAgent.

        Args:
            store: Optional VectorStore instance. Defaults to the global vector_store.
        """
        super().__init__(
            name="RetrievalAgent",
            description="Retrieves relevant documentation, library specs, algorithms, and coding patterns."
        )
        self.vector_store = store if store is not None else vector_store

    def run(self, state: ProjectState) -> ProjectState:
        """
        Execute the retrieval pipeline:
        1. Formulates search query from user requirements and structured specs.
        2. Retrieves top-k relevant knowledge documents using FAISS semantic search.
        3. Formats documents and prompts the LLM to synthesize targeted implementation advice.
        4. Populates state.retrieved_context with synthesized guidance and reference material.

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

        # Build prompt for LLM synthesis including retrieved documents
        prompt = f"""You are a Principal Software Engineer and Algorithm Specialist.
Analyze the user problem requirement and the retrieved reference documentation below.
Synthesize actionable implementation guidance, recommended data structures, optimal time/space complexity, and critical edge cases for implementation.

Problem Requirement:
\"\"\"
{query}
\"\"\"

Retrieved Reference Knowledge:
\"\"\"
{formatted_docs if formatted_docs else 'No specific reference documents matched.'}
\"\"\"

Provide concise, high-signal technical guidance for the coding agent.
"""

        try:
            llm_guidance = generate(
                prompt=prompt,
                system_prompt="You are a Principal Software Engineer specializing in algorithms and systems architecture.",
                max_tokens=1024,
            )
        except Exception as e:
            self.log(f"LLM synthesis fallback: {e}")
            llm_guidance = ""

        # Update state with synthesized guidance and reference patterns
        if llm_guidance and not llm_guidance.strip().startswith("def solution"):
            state.retrieved_context = (
                f"### Synthesized Implementation Guidance\n"
                f"{llm_guidance.strip()}\n\n"
                f"### Retrieved Reference Patterns\n"
                f"{formatted_docs}"
            )
        else:
            state.retrieved_context = formatted_docs or "No reference documents retrieved."

        state.action_history.append(self.name)
        state.step_count += 1
        self.log(f"Retrieved {len(retrieved_docs)} reference documents and synthesized context.")
        return state
