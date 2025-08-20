import numpy as np

from collections.abc import Mapping, Callable
from typing import Type
from sympy import Symbol, symbols

from lambeq import CircuitAnsatz
from lambeq.backend.grammar import Box, Functor, Ty

from lambeq.backend.quantum import (
    Bra,
    CRx, CRz,
    Diagram as Circuit,
    Discard,
    H, CX,
    Id,
    Ket,
    Rx, Rz,
    Rotation,
    quantum,
    qubit,
)

computational_basis = Id(qubit)


class RxAnsatz(CircuitAnsatz):
    """Simple Ansatz based on a single Rx per parameter per qubit

    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        return (self.n_layers, n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            print('>>>')
            print(params)
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            circuit = Id(n_qubits)

            for thetas in params:
                circuit >>= Id().tensor(*map(Rx, thetas))

        return circuit  # type: ignore[return-value]
    
    # Redfine _ar to override single qubit restriction
    def _ar(self, _: Functor, box: Box) -> Circuit:
        label = self._summarise_box(box)
        dom, cod = self.ob_size(box.dom), self.ob_size(box.cod)

        n_qubits = max(dom, cod)
        if n_qubits == 0:
            circuit = Id()
        elif n_qubits == 1:
            # Usually, a single qubit is hard-coded to be Rx(param[0]), Rz(param[1]), Rx(param[2]) in sequence
            # As this is very atypical use of Lambeq, this rule is overwritten to apply a single Rx gate
            syms = symbols(f'{label}_0:{self.n_single_qubit_params}',
                           cls=Symbol)
            for rot, sym in zip([self.single_qubit_rotations[0]], syms):
                circuit = rot(sym)
        else:
            params_shape = self.params_shape(n_qubits)
            syms = symbols(f'{label}_0:{np.prod(params_shape)}', cls=Symbol)
            params: np.ndarray = np.array(syms).reshape(params_shape)
            circuit = self.circuit(n_qubits, params)

        if cod > dom:
            circuit = Id(dom) @ Ket(*[0]*(cod - dom)) >> circuit
        elif cod < dom:
            if self.discard:
                circuit >>= Id(cod) @ Id().tensor(
                    *[Discard() for _ in range(dom - cod)]
                )
            else:
                circuit >>= Id(cod).tensor(
                    *[self.postselection_basis] * (dom-cod))
                circuit >>= Id(cod) @ Bra(*[0]*(dom - cod))
        return circuit
    
class RxHAnsatz(CircuitAnsatz):
    """Simple Ansatz based on a single Rx per parameter per qubit, followed by a layer of Hadamard gates

    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        return (self.n_layers, n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            print('>>>')
            print(params)
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            circuit = Id(n_qubits)

            hadamards = Id().tensor(*(n_qubits * [H]))
            
            for thetas in params:
                circuit >>= Id().tensor(*map(Rx, thetas))
            circuit >>= hadamards

        return circuit  # type: ignore[return-value]
    
    # Redfine _ar to override single qubit restriction
    def _ar(self, _: Functor, box: Box) -> Circuit:
        label = self._summarise_box(box)
        dom, cod = self.ob_size(box.dom), self.ob_size(box.cod)

        n_qubits = max(dom, cod)
        if n_qubits == 0:
            circuit = Id()
        elif n_qubits == 1:
            # Usually, a single qubit is hard-coded to be Rx(param[0]), Rz(param[1]), Rx(param[2]) in sequence
            # As this is very atypical use of Lambeq, this rule is overwritten
            syms = symbols(f'{label}_0:{self.n_single_qubit_params}',
                           cls=Symbol)
            for rot, sym in zip([self.single_qubit_rotations[0]], syms):
                circuit = rot(sym)
                circuit >>= Id().tensor(*(n_qubits * [H]))
        else:
            params_shape = self.params_shape(n_qubits)
            syms = symbols(f'{label}_0:{np.prod(params_shape)}', cls=Symbol)
            params: np.ndarray = np.array(syms).reshape(params_shape)
            circuit = self.circuit(n_qubits, params)

        if cod > dom:
            circuit = Id(dom) @ Ket(*[0]*(cod - dom)) >> circuit
        elif cod < dom:
            if self.discard:
                circuit >>= Id(cod) @ Id().tensor(
                    *[Discard() for _ in range(dom - cod)]
                )
            else:
                circuit >>= Id(cod).tensor(
                    *[self.postselection_basis] * (dom-cod))
                circuit >>= Id(cod) @ Bra(*[0]*(dom - cod))
        return circuit
    
class HRxHAnsatz(CircuitAnsatz):
    """Simple Ansatz made of a layer of ansatz, embedding rotational gates, and a second layer of Hadamard gates

    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        return (self.n_layers, n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            print('>>>')
            print(params)
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            circuit = Id(n_qubits)

            hadamards = Id().tensor(*(n_qubits * [H]))
            circuit >>= hadamards
            for thetas in params:
                circuit >>= Id().tensor(*map(Rx, thetas))
            circuit >>= hadamards

        return circuit  # type: ignore[return-value]

class RzAnsatz(CircuitAnsatz):
    """Simple Ansatz based on a single Rx per parameter per qubit

    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        return (self.n_layers, n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            print('>>>')
            print(params)
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            circuit = Id(n_qubits)

            for thetas in params:
                circuit >>= Id().tensor(*map(Rz, thetas))

        return circuit  # type: ignore[return-value]
    
    # Redfine _ar to override single qubit restriction
    def _ar(self, _: Functor, box: Box) -> Circuit:
        label = self._summarise_box(box)
        dom, cod = self.ob_size(box.dom), self.ob_size(box.cod)

        n_qubits = max(dom, cod)
        if n_qubits == 0:
            circuit = Id()
        elif n_qubits == 1:
            # Usually, a single qubit is hard-coded to be Rx(param[0]), Rz(param[1]), Rx(param[2]) in sequence
            # As this is very atypical use of Lambeq, this rule is overwritten to apply a single Rz gate
            syms = symbols(f'{label}_0:{self.n_single_qubit_params}',
                           cls=Symbol)
            for rot, sym in zip([self.single_qubit_rotations[1]], syms):
                circuit = rot(sym)
        else:
            params_shape = self.params_shape(n_qubits)
            syms = symbols(f'{label}_0:{np.prod(params_shape)}', cls=Symbol)
            params: np.ndarray = np.array(syms).reshape(params_shape)
            circuit = self.circuit(n_qubits, params)

        if cod > dom:
            circuit = Id(dom) @ Ket(*[0]*(cod - dom)) >> circuit
        elif cod < dom:
            if self.discard:
                circuit >>= Id(cod) @ Id().tensor(
                    *[Discard() for _ in range(dom - cod)]
                )
            else:
                circuit >>= Id(cod).tensor(
                    *[self.postselection_basis] * (dom-cod))
                circuit >>= Id(cod) @ Bra(*[0]*(dom - cod))
        return circuit
    
class RzHAnsatz(CircuitAnsatz):
    """Simple Ansatz based on a single Rx per parameter per qubit, followed by a layer of Hadamard gates

    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        return (self.n_layers, n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            print('>>>')
            print(params)
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            circuit = Id(n_qubits)

            hadamards = Id().tensor(*(n_qubits * [H]))
            
            for thetas in params:
                circuit >>= Id().tensor(*map(Rz, thetas))
            circuit >>= hadamards

        return circuit  # type: ignore[return-value]
    
class HRzHAnsatz(CircuitAnsatz):
    """Simple Ansatz made of a layer of ansatz, embedding rotational gates, and a second layer of Hadamard gates

    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        return (self.n_layers, n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            print('>>>')
            print(params)
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            circuit = Id(n_qubits)

            hadamards = Id().tensor(*(n_qubits * [H]))
            circuit >>= hadamards
            for thetas in params:
                circuit >>= Id().tensor(*map(Rz, thetas))
            circuit >>= hadamards

        return circuit  # type: ignore[return-value]

class EntangledRotation(CircuitAnsatz):
    """This ansatz entangles all qubits (in the form of a large GHZ state), then applies rotations
    
    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        return (self.n_layers, n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            circuit = Id(n_qubits)

            # Entangle all qubits (resembling a GHZ state)
            circuit >>= H @ Id(2)
            
            sublayer1 = Id().tensor(*(n_qubits * [Id(1)]))

            for i in range(n_qubits-1):
                sublayer1 = sublayer1.CX(i, i+1)
                    
            circuit >>= sublayer1

        # Rotate
        for thetas in params:
                circuit >>= Id().tensor(*map(Rx, thetas))

        return circuit  # type: ignore[return-value]
    
class TuningRxAnsatz(CircuitAnsatz):
    """Simple Ansatz based on a single Rx per parameter per qubit, followed by a general tuning rotation. 
    Abandoned as 'tuning' rotations automatically performed by subsequent comparison ansatz

    Variously described as qubit https://arxiv.org/pdf/2001.00030 and rotational https://arxiv.org/pdf/2504.17690 encoding in literature 

    """
    
    # Boiler plate initialisation
    def __init__(self,
                 ob_map: Mapping[Ty, int],
                 n_layers: int,
                 n_single_qubit_params: int = 3,
                 discard: bool = False,
                 single_qubit_rotations: list[Type[Rotation]] | None = None,
                 postselection_basis: Circuit = computational_basis,
                 n_ancillas: int | Mapping[Box, int] | Callable[[Box], int] = 0
                 ) -> None:
        self.ob_map = {src: qubit ** ty if isinstance(ty, int) else ty
                       for src, ty in ob_map.items()}
        self.n_layers = n_layers
        self.n_single_qubit_params = n_single_qubit_params
        self.discard = discard
        self.postselection_basis = postselection_basis
        self.single_qubit_rotations = single_qubit_rotations or [Rx, Rz]
        self.n_ancillas = n_ancillas

        self.functor = Functor(target_category=quantum,
                               ob=self._ob,
                               ar=self._ar)
        
        self.tuning_qubits = 0

    # Ensure correct number of params for circuit are calculated
    def params_shape(self, n_qubits: int) -> tuple[int, ...]:
        self.tuning_qubits = n_qubits
        return (self.n_layers, 2*n_qubits)

    # Custom circuit model implementing rotational encoding scheme
    def circuit(self, n_qubits: int, params: np.ndarray) -> Circuit:
        if n_qubits == 1:
            print('>>>')
            print(params)
            circuit = Rx(params[0]) >> Rz(params[1]) >> Rx(params[2])
        else:
            print(params)
            circuit = Id(n_qubits)

            for thetas in params:
                # print(thetas[0*n_qubits:1 * n_qubits])
                # print(thetas[[0,2,4]])
                # circuit >>= Id().tensor(*map(Rz,
                #                              thetas[0*n_qubits:1 * n_qubits]))
                # circuit >>= Id().tensor(*map(Rx, thetas[3:2*n_qubits]))

                circuit >>= Id().tensor(*map(Rx, thetas[[0,2,4]]))
                circuit >>= Id().tensor(*map(Rx, thetas[[1,3,5]]))

                # circuit >>= Id().tensor(*map(Rx, thetas[[2,4,5]]))
                # circuit >>= Id().tensor(*map(Rx, thetas[[0,3,1]]))

        return circuit  # type: ignore[return-value]