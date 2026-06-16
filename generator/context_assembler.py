"""Context assembler for dynamically assembling context from document chunks."""

from typing import List, Dict, Tuple
from collections import defaultdict

from models import DocumentChunk


class ContextAssembler:
    """Assembles context from document chunks with token limit and section grouping."""

    def __init__(self, max_tokens: int, token_counter):
        """
        Initialize ContextAssembler.

        Args:
            max_tokens: Maximum number of tokens allowed in the assembled context.
            token_counter: Token counter instance for estimating token counts.
        """
        self.max_tokens = max_tokens
        self.token_counter = token_counter

    def assemble(self, chunks: List[DocumentChunk]) -> str:
        """
        Assemble context from chunks, grouped by section and limited by token count.

        Chunks should be pre-sorted by relevance (highest first). The assembler will:
        1. Group chunks by section_path
        2. Add section titles for each group
        3. Format as: 【section_path】\n[chunk_id] text...
        4. Limit total tokens to max_tokens, prioritizing complete chunks
        5. Keep table chunks in their respective sections

        Args:
            chunks: List of DocumentChunk objects, ideally sorted by relevance.

        Returns:
            Assembled context string.
        """
        if not chunks:
            return ""

        # Group chunks by section_path
        sections = self._group_by_section(chunks)

        # Extract section titles from chunks (first chunk that looks like a title)
        section_titles = self._extract_section_titles(sections)

        # Build context sections with titles
        context_sections = []
        used_tokens = 0

        for section_path, section_chunks in sections.items():
            # Get section title
            title = section_titles.get(section_path, section_path)

            # Build formatted section content
            section_content, section_tokens = self._build_section_content(
                section_path, title, section_chunks
            )

            # Check if adding this section would exceed token limit
            if used_tokens + section_tokens > self.max_tokens:
                # Try to add partial content from this section
                partial_content = self._build_partial_section(
                    section_path, title, section_chunks,
                    remaining_tokens=self.max_tokens - used_tokens
                )
                if partial_content:
                    context_sections.append(partial_content)
                break

            context_sections.append(section_content)
            used_tokens += section_tokens

        return "\n\n".join(context_sections)

    def _group_by_section(self, chunks: List[DocumentChunk]) -> Dict[str, List[DocumentChunk]]:
        """
        Group chunks by their section_path.

        Args:
            chunks: List of DocumentChunk objects.

        Returns:
            Dictionary mapping section_path to list of chunks.
        """
        sections = defaultdict(list)
        for chunk in chunks:
            sections[chunk.metadata.section_path].append(chunk)
        return dict(sections)

    def _extract_section_titles(self, sections: Dict[str, List[DocumentChunk]]) -> Dict[str, str]:
        """
        Extract section titles from chunks.

        Looks for chunks that appear to be section titles (short text, often starting with numbers).

        Args:
            sections: Dictionary of section_path to chunks.

        Returns:
            Dictionary mapping section_path to extracted title.
        """
        titles = {}

        for section_path, section_chunks in sections.items():
            # Look for a potential title in the chunks
            for chunk in section_chunks:
                text = chunk.text.strip()

                # Heuristic: title is usually short and might start with number/letter
                if len(text) < 100 and self._is_likely_title(text):
                    titles[section_path] = text
                    break

            # If no title found, use section_path itself
            if section_path not in titles:
                titles[section_path] = section_path

        return titles

    def _is_likely_title(self, text: str) -> bool:
        """
        Check if text looks like a section title.

        Args:
            text: Text to check.

        Returns:
            True if text appears to be a title.
        """
        # Check if starts with number pattern (e.g., "1.1", "3.2.1")
        import re
        if re.match(r'^[\d\.]+\s', text):
            return True

        # Check if starts with common title keywords
        title_keywords = ['第', '章', '节', 'chapter', 'section', 'Chapter', 'Section']
        if any(text.startswith(kw) for kw in title_keywords):
            return True

        # Check if text is short (less than 50 chars) and not ending with period
        if len(text) < 50 and not text.endswith('。') and not text.endswith('.'):
            return True

        return False

    def _build_section_content(
        self,
        section_path: str,
        title: str,
        chunks: List[DocumentChunk]
    ) -> Tuple[str, int]:
        """
        Build formatted content for a section.

        Args:
            section_path: Section path identifier.
            title: Section title.
            chunks: List of chunks in this section.

        Returns:
            Tuple of (formatted_content, token_count).
        """
        # Format section header
        section_header = f"【{title}】"

        # Format chunks
        chunk_contents = []
        for chunk in chunks:
            chunk_label = f"[片段{chunk.metadata.chunk_id}]"
            chunk_contents.append(f"{chunk_label} {chunk.text}")

        # Combine
        section_text = f"{section_header}\n" + "\n".join(chunk_contents)

        # Count tokens
        token_count = self.token_counter.count(section_text)

        return section_text, token_count

    def _build_partial_section(
        self,
        section_path: str,
        title: str,
        chunks: List[DocumentChunk],
        remaining_tokens: int
    ) -> str:
        """
        Build partial section content that fits within remaining token budget.

        Prioritizes keeping complete chunks.

        Args:
            section_path: Section path identifier.
            title: Section title.
            chunks: List of chunks in this section.
            remaining_tokens: Maximum tokens allowed for this partial section.

        Returns:
            Formatted partial section content, or empty string if cannot fit.
        """
        if remaining_tokens <= 0:
            return ""

        # Reserve tokens for section header
        section_header = f"【{title}】"
        header_tokens = self.token_counter.count(section_header) + 1  # +1 for newline

        if remaining_tokens <= header_tokens:
            return ""

        available_tokens = remaining_tokens - header_tokens
        chunk_contents = []

        for chunk in chunks:
            chunk_label = f"[片段{chunk.metadata.chunk_id}]"
            chunk_text = f"{chunk_label} {chunk.text}"
            chunk_tokens = self.token_counter.count(chunk_text)

            # Add newline token if not first chunk
            if chunk_contents:
                chunk_tokens += 1

            if chunk_tokens <= available_tokens:
                chunk_contents.append(chunk_text)
                available_tokens -= chunk_tokens
            else:
                # Cannot fit this complete chunk, stop
                break

        if not chunk_contents:
            return ""

        return section_header + "\n" + "\n".join(chunk_contents)
