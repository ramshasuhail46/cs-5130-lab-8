"""Ways of finding the closest tile for each cell colour.

Every matcher has fit() and match(), so MosaicBuilder can use any of them.
To add a new one, subclass TileMatcher and add it to MATCHERS.
"""
import numpy as np
from scipy.spatial import cKDTree


class TileMatcher:
    """Base class for matchers."""

    def fit(self, features):
        """Store the tile colours (n_tiles, 3). Returns self."""
        raise NotImplementedError

    def match(self, queries):
        """Return the index of the closest tile for each query colour (n, 3)."""
        raise NotImplementedError


class KDTreeMatcher(TileMatcher):
    """Uses a k-d tree, so each lookup is O(log n_tiles)."""

    def fit(self, features):
        """Build the k-d tree from the tile colours."""
        self.tree = cKDTree(features)
        return self

    def match(self, queries):
        """Find the nearest tile for every query colour."""
        _, idx = self.tree.query(queries)
        return idx


class BruteForceMatcher(TileMatcher):
    """Compares every query with every tile using NumPy broadcasting."""

    def fit(self, features):
        """Keep the tile colours."""
        self.features = np.asarray(features, dtype=np.float32)
        return self

    def match(self, queries):
        """Compute all squared distances and take the smallest."""
        diff = queries[:, None, :] - self.features[None, :, :]
        return np.argmin((diff ** 2).sum(axis=2), axis=1)


MATCHERS = {"kdtree": KDTreeMatcher, "brute": BruteForceMatcher}


def make_matcher(matcher):
    """Get a matcher from its name ("kdtree" or "brute") or return the object given.

    Args:
        matcher (str or TileMatcher): Matcher name or instance.

    Returns:
        TileMatcher: The matcher.

    Raises:
        ValueError: If the name is unknown.
    """
    if isinstance(matcher, TileMatcher):
        return matcher
    if matcher not in MATCHERS:
        raise ValueError(f"unknown matcher {matcher!r}, use one of {list(MATCHERS)}")
    return MATCHERS[matcher]()
