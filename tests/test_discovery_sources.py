from distriml.discovery.sources import DnsSource, SeedSource


def test_seeds_keep_order_without_duplicates():
    source = SeedSource(("b:1", "a:1", "b:1"))
    assert source.addresses() == ["b:1", "a:1"]


def test_dns_adds_port_and_resolves_every_time():
    answers = [["10.0.0.1", "10.0.0.1"], ["10.0.0.2"]]
    source = DnsSource("distriml-db", 8080, resolver=lambda name: answers.pop(0))
    assert source.addresses() == ["10.0.0.1:8080"]
    assert source.addresses() == ["10.0.0.2:8080"]


def test_dns_failure_gives_empty_list():
    def broken(name):
        raise OSError("sin DNS")

    assert DnsSource("distriml-db", 8080, resolver=broken).addresses() == []


def test_empty_name_does_not_resolve():
    def must_not_be_called(name):
        raise AssertionError("no debía resolver")

    assert DnsSource("", 8080, resolver=must_not_be_called).addresses() == []