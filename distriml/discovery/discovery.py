"""Descubrimiento de nodos, común a todos los tipos de nodo.

Responde a una sola pregunta: «¿a qué direcciones puedo hablar?». No decide quién es miembro del cluster
(eso lo escribe la DB en su registro replicado) ni a quién se ve ahora (eso lo calcula el sync). Una dirección
descubierta NO es un par alcanzable hasta que la DB lo confirme.

Fuentes de direcciones candidatas: la ip-cache en disco, la resolución del nombre DNS y las semillas
estáticas. Se complementan: el DNS descubre nodos nuevos y cambios de IP pero puede fallar durante una
partición; la ip-cache sigue funcionando sin DNS pero no descubre nada nuevo; las semillas permiten el
primer arranque.

Algoritmo:
    al arrancar:  candidatas = ip_cache ∪ DNS(nombre) ∪ semillas
                  para cada candidata: Hello; se acepta la respuesta solo si el cluster_id coincide
                  (y, si ya se conoce el node_id esperado, si coincide también)
                  si ninguna responde: reintentar cada t_disc_ms con backoff; nunca se inventa un cluster
    cada t_disc_ms: re-resolver el DNS y añadir direcciones nuevas
    al responder una dirección: ip_cache[node_id] = esa dirección (persistida)
    cuando una dirección deja de responder: probar la siguiente de la ip-cache y las del DNS

La identidad es el node_id, no la IP: un cambio de IP, o una IP reutilizada por otro nodo, no confunde al cluster.

Uso desde cada tipo de nodo:
    DB      `peers(Role.DB)` para saber a qué direcciones mandar sus Digest, y `on_peer_found` para lanzar
            un JoinRequest cuando alguien responde y no figura en la membership.
    worker  `any_db()` para elegir la DB contra la que trabajar (cualquiera vale: ella reenvía al coordinador).
    cliente `any_db()` (o el nombre DNS / una dirección directa, sin usar esta clase).
"""
from __future__ import annotations

from typing import Callable
import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor


from distriml.common.config import Config
from distriml.common.messages import Hello, HelloReply, NodeInfo, Role
from distriml.common.errors import ContractError
from distriml.common.log import get_logger
from distriml.discovery.ip_cache import IpCache
from distriml.discovery.sources import AddressSource, DnsSource, SeedSource
from distriml.common.routes import NODE_HELLO
from distriml.common.transport import PeerClient, TransportError


_HELLO_TIMEOUT_S = 2.0
_FIRST_RETRY_S = 0.5

class Discovery:
    def __init__(self, cfg: Config, me: NodeInfo, transport: PeerClient | None = None,
                 sources: list[AddressSource] | None = None, ip_cache: IpCache | None = None):
        """`me`: identidad de este nodo (la que se envía en los Hello).
        `transport`, `sources` e `ip_cache` se pueden sustituir en las pruebas."""
        self.cfg = cfg
        self.me = me
        self.log = get_logger("discovery")
        self.transport = transport or PeerClient()
        self.sources = sources if sources is not None else [
            DnsSource(cfg.dns_name, cfg.api_port), SeedSource(cfg.seeds)]
        self.ip_cache = ip_cache or IpCache(cfg.data_dir / "ip-cache.json")

        self._lock = threading.Lock()
        self._nodes: dict[str, NodeInfo] = {}       # node_id -> nodo que respondió (con la dirección usada)
        self._greeters: dict[str, str] = {}         # node_id -> dirección anunciada por quien nos saludó
        self._down: set[str] = set()                # direcciones que alguien marcó como caídas
        self._callbacks: list[Callable[[NodeInfo], None]] = []
        self._turn = 0
        self._stopping = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ ciclo de vida
    def start(self) -> None:
        """Lanza el hilo de descubrimiento (bucle de arranque y bucle cada t_disc_ms)."""
        if self._thread is not None:
            return
        self._stopping.clear()
        self._thread = threading.Thread(target=self._loop, name="discovery", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _loop(self) -> None:
        period = self.cfg.t_disc_ms / 1000
        retry = _FIRST_RETRY_S
        while not self._stopping.is_set():
            self._wake.clear()          # un aviso que llegue durante la ronda no se pierde
            try:
                answered = self.run_round()
            except Exception:           # el hilo no puede morir por un fallo puntual
                self.log.exception("falló la ronda de descubrimiento")
                answered = 0
            if answered:
                delay, retry = period, _FIRST_RETRY_S
            else:                       # nadie responde: reintentos cada vez más espaciados
                delay, retry = min(retry, period), min(retry * 2, period)
            self._wake.wait(delay)


    # ------------------------------------------------------------------ una ronda
    def run_round(self) -> int:
        """Saluda a todas las candidatas y actualiza lo que se sabe. Devuelve cuántos nodos respondieron."""
        candidates = self._candidates()
        if not candidates:
            return 0
        with ThreadPoolExecutor(max_workers=min(len(candidates), 16)) as pool:
            replies = list(pool.map(self._greet, candidates))

        answers: dict[str, list[tuple[str, NodeInfo]]] = {}
        for address, node in zip(candidates, replies):
            if node is not None:
                answers.setdefault(node.node_id, []).append((address, node))
        self._update(answers)
        return len(answers)

    def _candidates(self) -> list[str]:
        with self._lock:
            found = [node.address for node in self._nodes.values()]
            found += self._greeters.values()
        found += self.ip_cache.all_addresses()
        for source in self.sources:
            found += source.addresses()
        return [a for a in dict.fromkeys(found) if a != self.me.address]

    def _greet(self, address: str) -> NodeInfo | None:
        """Envía un Hello. None si no responde o si la respuesta no vale."""
        try:
            reply = self.transport.post_json(address, NODE_HELLO, Hello(sender=self.me).to_dict(),
                                             timeout_s=_HELLO_TIMEOUT_S)
            node = HelloReply.from_dict(reply).responder
        except (TransportError, ContractError, KeyError, ValueError, TypeError) as exc:
            self.log.debug("%s no vale como nodo: %s", address, exc)
            return None
        if node.cluster_id != self.me.cluster_id or node.node_id == self.me.node_id:
            return None
        return node

    def _update(self, answers: dict[str, list[tuple[str, NodeInfo]]]) -> None:
        changed: list[NodeInfo] = []
        with self._lock:
            taken = {address: node_id for node_id, replies in answers.items() for address, _ in replies}
            # una dirección que ahora es de otro nodo deja de valer para el anterior
            for node_id, node in list(self._nodes.items()):
                if node_id not in answers and node.address in taken:
                    del self._nodes[node_id]
            for node_id, replies in answers.items():
                old = self._nodes.get(node_id)
                by_address = dict(replies)
                # si la dirección actual sigue respondiendo se conserva: no hay que ir saltando entre varias
                address = old.address if old and old.address in by_address else replies[0][0]
                node = dataclasses.replace(by_address[address], address=address)
                self._nodes[node_id] = node
                self._down.difference_update(by_address)
                if old != node:
                    changed.append(node)
                self.ip_cache.record(node_id, address)
            callbacks = list(self._callbacks)

        if answers:
            try:
                self.ip_cache.save()
            except OSError as exc:
                self.log.warning("no se pudo guardar la ip-cache: %s", exc)
        for node in changed:
            self.log.info("nodo %s (%s) en %s", node.node_id, node.role.value, node.address)
            for callback in callbacks:
                try:
                    callback(node)
                except Exception:
                    self.log.exception("falló un aviso de on_peer_found")


    # ------------------------------------------------------------------ lado servidor (se monta en la API de cada nodo)
    def handle_hello(self, hello: Hello) -> HelloReply:
        """Atiende un saludo: registra al que saluda como candidato y responde con la identidad propia.
        Si el cluster_id no coincide levanta ContractError 409 (cluster distinto)."""
        sender = hello.sender
        if sender.cluster_id != self.me.cluster_id:
            raise ContractError(409, "cluster_mismatch", f"este nodo es del cluster {self.me.cluster_id}")
        if sender.node_id != self.me.node_id:
            with self._lock:
                known = self._nodes.get(sender.node_id)
                is_news = (self._greeters.get(sender.node_id) != sender.address
                           and (known is None or known.address != sender.address))
                self._greeters[sender.node_id] = sender.address
            if is_news:
                self._wake.set()        # saludarlo pronto, sin esperar a la siguiente ronda
        return HelloReply(responder=self.me)

    
    # ------------------------------------------------------------------ lado cliente (lo usan DB y worker)
    def peers(self, role: Role | None = None) -> list[NodeInfo]:
        """Nodos que han respondido a un Hello con el cluster_id correcto (filtrables por rol)."""
        with self._lock:
            return [self._nodes[k] for k in sorted(self._nodes) if role is None or self._nodes[k].role == role]

    def address_of(self, node_id: str) -> str | None:
        """Última dirección conocida de un nodo, o None."""
        with self._lock:
            node = self._nodes.get(node_id)
        if node is not None:
            return node.address
        cached = self.ip_cache.get(node_id)
        return cached[0] if cached else None


    def any_db(self) -> NodeInfo | None:
        """Una DB a la que hablar, o None si aún no se ha encontrado ninguna.
        Rota entre las conocidas para no cargar siempre la misma."""
        dbs = self.peers(Role.DB)
        with self._lock:
            alive = [node for node in dbs if node.address not in self._down]
            if not alive:
                return None
            self._turn += 1
            return alive[(self._turn - 1) % len(alive)]

    def mark_unreachable(self, address: str) -> None:
        """Quien llama avisa de que una dirección no respondió: se prueba la siguiente candidata."""
        with self._lock:
            self._down.add(address)
        self._wake.set()

    def on_peer_found(self, callback: Callable[[NodeInfo], None]) -> None:
        """Registra una función que se llama cada vez que aparece un nodo nuevo o cambia de dirección."""
        with self._lock:
            self._callbacks.append(callback)