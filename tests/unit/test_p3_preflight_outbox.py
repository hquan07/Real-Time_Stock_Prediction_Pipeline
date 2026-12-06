"""Large approved runs must publish every outbox page."""

from stock_pipeline.ingestion.market_price.worker import drain_outbox


def test_drain_outbox_publishes_more_than_one_page():
    class Store:
        def __init__(self):
            self.pages = iter((100, 100, 9, 0))
            self.calls = 0

        def publish_outbox(self, producer):
            assert producer is sentinel
            self.calls += 1
            return next(self.pages)

    sentinel = object()
    store = Store()
    assert drain_outbox(store, sentinel) == 209
    assert store.calls == 4
