"""O(|Q|) token-trie entity matcher replacing per-entity boundary regex scans.

Entity canonical names and aliases are indexed as normalized word-token
sequences. Matching scans the query tokens left to right using greedy
longest-phrase prefix matching, returning deduplicated entity IDs in order of
first appearance.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./_-][a-z0-9]+)*")


def _tokenize(text: str) -> list[str]:
    """Lowercase and split ``text`` into normalized word tokens."""
    return _TOKEN_RE.findall(text.lower())


class _TrieNode:
    __slots__ = ("children", "entity_id", "is_canonical")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.entity_id: str | None = None
        self.is_canonical: bool = False


class EntityTokenTrie:
    """Word-token trie for greedy longest-phrase entity mention matching."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        # entity_id -> set of token tuples currently mapped to it
        self._entity_terms: dict[str, set[tuple[str, ...]]] = {}
        # token tuple -> entity_id for every actively indexed term
        self._term_owner: dict[tuple[str, ...], str] = {}

    def clear(self) -> None:
        """Remove all indexed entities and aliases."""
        self._root = _TrieNode()
        self._entity_terms.clear()
        self._term_owner.clear()

    def insert(
        self,
        term: str,
        entity_id: str,
        *,
        is_canonical: bool = True,
    ) -> None:
        """Insert a term for ``entity_id``.

        Canonical entity names take precedence over alias collisions on the
        same normalized token sequence.
        """
        tokens = tuple(_tokenize(term))
        if not tokens:
            return

        node = self._root
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                child = _TrieNode()
                node.children[token] = child
            node = child

        existing = node.entity_id
        if (
            existing is not None
            and existing != entity_id
            and (not is_canonical or node.is_canonical)
        ):
            # Existing canonical wins, or both are aliases: keep existing.
            return

        if existing is not None and existing != entity_id:
            # New canonical displaces existing alias mapping.
            old_terms = self._entity_terms.get(existing)
            if old_terms is not None:
                old_terms.discard(tokens)
                if not old_terms:
                    self._entity_terms.pop(existing, None)
            self._term_owner.pop(tokens, None)

        node.entity_id = entity_id
        node.is_canonical = bool(is_canonical or (existing == entity_id and node.is_canonical))
        self._entity_terms.setdefault(entity_id, set()).add(tokens)
        self._term_owner[tokens] = entity_id

    def remove_entity(self, entity_id: str) -> None:
        """Remove every term currently mapped to ``entity_id``."""
        terms = self._entity_terms.pop(entity_id, None)
        if terms is None:
            return

        for tokens in terms:
            if self._term_owner.get(tokens) != entity_id:
                continue
            self._term_owner.pop(tokens, None)
            node = self._root
            path: list[tuple[_TrieNode, str]] = []
            for token in tokens:
                child = node.children.get(token)
                if child is None:
                    break
                path.append((node, token))
                node = child
            else:
                node.entity_id = None
                node.is_canonical = False
                # Prune empty leaf nodes.
                for parent, token in reversed(path):
                    child = parent.children.get(token)
                    if child is None:
                        break
                    if child.entity_id is None and not child.children:
                        del parent.children[token]
                    else:
                        break

    def match_text(self, text: str) -> list[str]:
        """Return matching entity IDs in order of first appearance."""
        tokens = _tokenize(text)
        if not tokens or not self._root.children:
            return []

        matches: list[str] = []
        seen: set[str] = set()
        i = 0
        n = len(tokens)
        while i < n:
            node = self._root
            best_entity: str | None = None
            best_len = 0
            j = i
            while j < n:
                child = node.children.get(tokens[j])
                if child is None:
                    break
                node = child
                j += 1
                if node.entity_id is not None:
                    best_entity = node.entity_id
                    best_len = j - i

            if best_entity is not None and best_len > 0:
                if best_entity not in seen:
                    seen.add(best_entity)
                    matches.append(best_entity)
                i += best_len
            else:
                i += 1

        return matches

    def __len__(self) -> int:
        """Return the number of distinct indexed terms."""
        return len(self._term_owner)
