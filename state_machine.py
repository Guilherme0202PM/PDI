"""Motor genérico de máquina de estados finita.

Não conhece imagens nem OpenCV: o tipo do contexto (`C`) é definido por quem usa. Cada estado recebe o
contexto, devolve um novo contexto (sem alterar o recebido) e a máquina escolhe a próxima transição
pelas guardas. Uma `StateMachine` também é um `State`, então máquinas podem ser aninhadas.

    maquina = MaquinaEstados.linear([Abrir(), Fechar(), Selecionar()])
    resultado = maquina.executar(contexto)
    for passo in maquina.passos(contexto):          # trilha completa de estados
        mostrar(passo.nome, passo.contexto)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

C = TypeVar("C")

DEFAULT_STEP_LIMIT = 1000
DUPLICATE_SUFFIX = "#{}"
DEFAULT_GUARD_LABEL = "guarda"


class MachineError(Exception):
    """Base dos erros do motor."""


class InvalidMachine(MachineError):
    """A estrutura da máquina tem problemas (ver `validate`)."""


class UnknownState(MachineError):
    """Nome de estado que não foi adicionado à máquina."""


class NoTransition(MachineError):
    """Estado não final sem nenhuma transição cuja guarda seja verdadeira."""


class StepLimitExceeded(MachineError):
    """A execução passou do número máximo de passos (provável laço infinito)."""


class State(ABC, Generic[C]):
    """Um passo da máquina: transforma o contexto sem alterar o original."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def execute(self, context: C) -> C: ...


@dataclass(frozen=True)
class Transition(Generic[C]):
    source: str
    target: str
    guard: Callable[[C], bool] | None = None
    label: str | None = None

    def holds(self, context: C) -> bool:
        return self.guard is None or bool(self.guard(context))

    @property
    def description(self) -> str:
        if self.guard is None:
            return ""
        return self.label or getattr(self.guard, "__name__", DEFAULT_GUARD_LABEL)


@dataclass(frozen=True)
class Step(Generic[C]):
    """Um estado já executado: `context` é o resultado dele; `transition` é a tomada em seguida."""

    name: str
    state: State[C]
    context: C
    transition: Transition[C] | None


Observer = Callable[[str, Any], None]


class StateMachine(State[C]):
    def __init__(self, name: str = "MaquinaEstados", max_steps: int = DEFAULT_STEP_LIMIT):
        self._name = name
        self.max_steps = max_steps
        self._states: dict[str, State[C]] = {}
        self._outgoing: dict[str, list[Transition[C]]] = {}
        self._initial: str | None = None
        self._finals: set[str] = set()
        self._on_enter: list[Observer] = []
        self._on_exit: list[Observer] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def states(self) -> dict[str, State[C]]:
        return dict(self._states)

    # ------------------------------------------------------------------ construção
    @classmethod
    def linear(cls, states: Sequence[State[C]], name: str = "Linear", **options) -> StateMachine[C]:
        """Máquina em que cada estado leva ao seguinte, na ordem da lista (nomes repetidos ganham sufixo)."""
        if not states:
            raise InvalidMachine("uma máquina linear precisa de pelo menos um estado")
        machine = cls(name, **options)
        names = [machine.add_state(state, name=machine._free_name(state.name)) for state in states]
        for source, target in zip(names, names[1:]):
            machine.add_transition(source, target)
        return machine.set_initial(names[0]).mark_final(names[-1])

    def add_state(self, state: State[C], name: str | None = None, *, initial: bool = False, final: bool = False) -> str:
        """Adiciona o estado e devolve o nome usado para referenciá-lo nas transições."""
        key = name or state.name
        if key in self._states:
            raise InvalidMachine(f"estado duplicado: {key!r}")
        self._states[key] = state
        self._outgoing[key] = []
        if initial:
            self.set_initial(key)
        if final:
            self.mark_final(key)
        return key

    def add_transition(
        self, source: str, target: str, guard: Callable[[C], bool] | None = None, label: str | None = None
    ) -> StateMachine[C]:
        self._require(source)
        self._require(target)
        self._outgoing[source].append(Transition(source, target, guard, label))
        return self

    def set_initial(self, name: str) -> StateMachine[C]:
        self._initial = self._require(name)
        return self

    def mark_final(self, *names: str) -> StateMachine[C]:
        self._finals.update(self._require(name) for name in names)
        return self

    def on_enter(self, observer: Observer) -> StateMachine[C]:
        """Registra `observer(name, context)`, chamado antes de cada estado executar."""
        self._on_enter.append(observer)
        return self

    def on_exit(self, observer: Observer) -> StateMachine[C]:
        """Registra `observer(name, context)`, chamado depois de cada estado executar."""
        self._on_exit.append(observer)
        return self

    # ------------------------------------------------------------------ execução
    def execute(self, context: C, start: str | None = None) -> C:
        for step in self.steps(context, start):
            context = step.context
        return context

    def steps(self, context: C, start: str | None = None) -> Iterator[Step[C]]:
        """Gera um `Step` por estado executado, até chegar a um estado final."""
        current = self._require(start) if start else self._require_initial()
        for _ in range(self.max_steps):
            step = self._execute_state(current, context)
            yield step
            if step.transition is None:
                return
            current, context = step.transition.target, step.context
        raise StepLimitExceeded(f"{self.name}: mais de {self.max_steps} passos")

    def _execute_state(self, name: str, context: C) -> Step[C]:
        state = self._states[name]
        self._notify(self._on_enter, name, context)
        new_context = state.execute(context)
        self._notify(self._on_exit, name, new_context)
        return Step(name, state, new_context, self._next_transition(name, new_context))

    def _next_transition(self, name: str, context: C) -> Transition[C] | None:
        if name in self._finals:
            return None
        for transition in self._outgoing[name]:
            if transition.holds(context):
                return transition
        raise NoTransition(f"{self.name}: nenhuma transição válida a partir de {name!r}")

    @staticmethod
    def _notify(observers: list[Observer], name: str, context: C) -> None:
        for observer in observers:
            observer(name, context)

    # ------------------------------------------------------------------ validação
    def validate(self) -> StateMachine[C]:
        """Levanta `InvalidMachine` listando todos os problemas encontrados."""
        problems = [*self._marking_problems(), *self._reachability_problems(), *self._guard_problems()]
        if problems:
            raise InvalidMachine(f"{self.name}: " + "; ".join(problems))
        return self

    def _marking_problems(self) -> list[str]:
        problems = []
        if self._initial is None:
            problems.append("sem estado inicial")
        if not self._finals:
            problems.append("sem estado final")
        return problems

    def _reachability_problems(self) -> list[str]:
        if self._initial is None:
            return []
        reached = self._reachable(self._initial)
        return [
            *self._describe("estados inalcançáveis", set(self._states) - reached),
            *self._describe("estados não finais sem saída", self._without_exit(reached)),
        ]

    def _without_exit(self, names: set[str]) -> set[str]:
        return {name for name in names if name not in self._finals and not self._outgoing[name]}

    @staticmethod
    def _describe(title: str, names: set[str]) -> list[str]:
        return [f"{title}: {sorted(names)}"] if names else []

    def _guard_problems(self) -> list[str]:
        """Uma transição sem guarda antes de outras torna as seguintes inalcançáveis."""
        return [
            f"transições sombreadas a partir de {name!r}"
            for name, outgoing in self._outgoing.items()
            if any(t.guard is None for t in outgoing[:-1])
        ]

    def _reachable(self, start: str) -> set[str]:
        seen, queue = {start}, deque([start])
        while queue:
            for transition in self._outgoing[queue.popleft()]:
                if transition.target not in seen:
                    seen.add(transition.target)
                    queue.append(transition.target)
        return seen

    # ------------------------------------------------------------------ documentação
    def to_mermaid(self) -> str:
        """Diagrama `stateDiagram-v2` do Mermaid (cole num bloco ```mermaid do README)."""
        ids = {name: f"e{i}" for i, name in enumerate(self._states)}
        return "\n".join(
            [
                "stateDiagram-v2",
                *self._mermaid_states(ids),
                *self._mermaid_start(ids),
                *self._mermaid_transitions(ids),
                *self._mermaid_finals(ids),
            ]
        )

    def _mermaid_states(self, ids: dict[str, str]) -> list[str]:
        return [f'    state "{name}" as {ids[name]}' for name in self._states]

    def _mermaid_start(self, ids: dict[str, str]) -> list[str]:
        return [] if self._initial is None else [f"    [*] --> {ids[self._initial]}"]

    def _mermaid_transitions(self, ids: dict[str, str]) -> list[str]:
        return [self._transition_line(t, ids) for outgoing in self._outgoing.values() for t in outgoing]

    def _mermaid_finals(self, ids: dict[str, str]) -> list[str]:
        return [f"    {ids[name]} --> [*]" for name in self._states if name in self._finals]

    @staticmethod
    def _transition_line(transition: Transition[C], ids: dict[str, str]) -> str:
        label = f" : {transition.description}" if transition.description else ""
        return f"    {ids[transition.source]} --> {ids[transition.target]}{label}"

    # ------------------------------------------------------------------ utilitários
    def _free_name(self, base: str) -> str:
        if base not in self._states:
            return base
        repetition = 2
        while f"{base}{DUPLICATE_SUFFIX.format(repetition)}" in self._states:
            repetition += 1
        return f"{base}{DUPLICATE_SUFFIX.format(repetition)}"

    def _require(self, name: str) -> str:
        if name not in self._states:
            raise UnknownState(f"{self.name}: estado {name!r} não existe")
        return name

    def _require_initial(self) -> str:
        if self._initial is None:
            raise InvalidMachine(f"{self.name}: sem estado inicial")
        return self._initial
