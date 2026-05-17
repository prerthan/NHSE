import numpy as np
from scipy import linalg
from scipy.sparse import issparse
from scipy.sparse.linalg import eigs as sparse_eigs


class EigensystemMixin:
    def compute_eigensystem(
        self,
        use_hermitian: bool = True,
        balance_matrix: bool = True,
        solver: str = "auto",
        mp_dps: int = None,
        **solver_kwargs,
    ) -> None:
        """
        Compute the eigensystem of the Hamiltonian with improved numerical stability.

        Parameters
        ----------
        use_hermitian : bool, default True
            If True and the Hamiltonian is Hermitian, use scipy.linalg.eigh.
        balance_matrix : bool, default True
            Whether to balance the matrix before computing the eigensystem.
        solver : {'auto', 'eig', 'eigh', 'eigs', 'mp'}, default 'auto'
            Solver to use:
            - 'eig': general dense eigensolver scipy.linalg.eig
            - 'eigh': Hermitian eigensolver scipy.linalg.eigh
            - 'eigs': sparse eigensolver scipy.sparse.linalg.eigs
            - 'mp': high-precision eigensolver using mpmath (small matrices only)
            - 'auto': choose 'eigh' if Hermitian and use_hermitian is True, otherwise 'eig'
        mp_dps : int, optional
            Decimal precision (number of digits) for mpmath if solver == 'mp'.
        solver_kwargs : dict
            Additional keyword arguments passed to the selected solver.

        Notes
        -----
        - Balancing the matrix (if enabled) can reduce the condition number and improve accuracy.
        - Eigenvectors are rescaled back to the original scaling if balance_matrix is used.
        - The 'mp' (mpmath) solver uses arbitrary-precision arithmetic and is suitable only for small matrices.
        """
        if self.hamiltonian is None:
            raise ValueError("Hamiltonian has not been initialized")

        # Convert sparse to dense if needed
        if issparse(self.hamiltonian):
            try:
                H = self.hamiltonian.toarray()
            except MemoryError:
                raise MemoryError("Sparse matrix too large to convert to dense for eigensolve")
        else:
            H = np.array(self.hamiltonian, copy=False)

        scales = None
        if balance_matrix:
            try:
                H, scales = linalg.balance(H, separate=True)
            except Exception:
                scales = None

        is_hermitian = use_hermitian and np.allclose(H, H.conj().T)

        choice = solver
        if choice == "auto":
            choice = "eigh" if is_hermitian else "eig"

        if choice == "eigh":
            if not is_hermitian:
                raise ValueError("Solver 'eigh' requires Hermitian matrix")
            spectrum, vecs = linalg.eigh(H, **solver_kwargs)
            left_vecs = vecs
            right_vecs = vecs
        elif choice == "eig":
            spectrum, left_vecs, right_vecs = linalg.eig(H, left=True, right=True, **solver_kwargs)
        elif choice == "eigs":
            spectrum, right_vecs = sparse_eigs(H, **solver_kwargs)
            left_vecs = None
        elif choice == "mp":
            try:
                import mpmath as mp
            except ImportError as e:
                raise ImportError("mpmath is required for solver 'mp'") from e

            if mp_dps is not None:
                mp.mp.dps = mp_dps

            # Build high-precision matrix
            H_mp = mp.matrix([[mp.mpc(x) for x in row] for row in H])
            # Compute high-precision eigensystem
            spectrum_mp, left_mp, right_mp = mp.eig(H_mp, left=True, right=True)

            # Convert results back to numpy arrays
            spectrum = np.array([complex(val) for val in spectrum_mp])
            right_vecs = np.column_stack([np.array([complex(v) for v in vec]) for vec in right_mp])
            left_vecs = np.column_stack([np.array([complex(v) for v in vec]) for vec in left_mp])
        else:
            raise ValueError(f"Unknown solver option '{choice}'")

        if scales is not None:
            # Reverse scaling: H_bal = D^-1 * H * D
            right_vecs = scales * right_vecs
            if left_vecs is not None:
                left_vecs = left_vecs / scales[:, np.newaxis]

        self.spectrum = spectrum
        self.states = right_vecs
        self.states_right = right_vecs
        self.states_left = left_vecs
