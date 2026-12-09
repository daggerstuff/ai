import unittest

import pytest

# Expected inventory count
EXPECTED_ITEM_COUNT = 2

from ai.research.consolidation.inventory import InventoryEngine, InventoryItem


class TestInventoryEngine(unittest.TestCase):
    def setUp(self):
        # Use in-memory engine without persistence
        self.engine = InventoryEngine()

    def test_add_and_get(self):
        item = self.engine.add_item(name="test", metadata={"a": 1})
        assert isinstance(item, InventoryItem)
        fetched = self.engine.get_item(item.id)
        assert fetched.name == "test"
        assert fetched.metadata == {"a": 1}

    def test_update(self):
        item = self.engine.add_item(name="orig")
        updated = self.engine.update_item(item.id, name="new", metadata={"b": 2})
        assert updated.name == "new"
        assert updated.metadata == {"b": 2}

    def test_remove(self):
        item = self.engine.add_item(name="to\u2011remove")
        self.engine.remove_item(item.id)
        with pytest.raises(KeyError):
            self.engine.get_item(item.id)

    def test_count_and_list(self):
        assert self.engine.count() == 0
        self.engine.add_item(name="one")
        self.engine.add_item(name="two")
        assert self.engine.count() == EXPECTED_ITEM_COUNT
        names = [i.name for i in self.engine.list_items()]
        assert sorted(names) == sorted(["one", "two"])


if __name__ == "__main__":
    unittest.main()
