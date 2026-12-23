"""Audit the fixed FeMoCo normalization floor and conditional gate budgets."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from dfthcsos.verify import E_GAP_FLOOR, heuristic_costs, load_inputs
from dfthcsos.scoreinfra.dfthc_math import (
    build_h1_prime, lambda_h2, reconstruct_u_vectors, reconstruct_x,
)


def components(w, z, eigenvalues):
    l1 = np.sum(np.abs(w), axis=1)
    wsum = np.sum(w, axis=1)
    one = np.sum(np.abs(eigenvalues) + eigenvalues)
    two = 0.5 * np.sum((l1 + np.abs(z + wsum)) ** 2 - z**2)
    return float(one), float(two)


def test_algebra():
    # The proof in the README is algebraic; this is a sign/convention regression.
    rng = np.random.default_rng(413231)
    for _ in range(100):
        w = rng.normal(size=(4, 12, 8))
        z = rng.normal(size=(4, 8))
        e = rng.normal(size=16)
        raw = np.abs(e).sum() + lambda_h2(w, z)
        gap_contrib = np.sum(np.abs(e)-e) + 0.5*np.sum(z*z)
        one, two = components(w, z, e)
        np.testing.assert_allclose(2*raw-gap_contrib, one+two, atol=1e-10)
        assert one >= -1e-12 and two >= -1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--anchor', required=True, type=Path)
    args = parser.parse_args()
    test_algebra()
    model = load_inputs(args.input)
    anchor = json.loads(args.anchor.read_text())
    baseline = json.loads(args.baseline.read_text())
    if not (anchor['status'] == baseline['status'] == 'PASS'):
        raise ValueError('Expected official PASS receipts')
    with np.load(args.input, allow_pickle=False) as data:
        vectors = reconstruct_u_vectors(data['angle_words']/64., data['tree_edges'])
    r,b,c = model.w.shape
    if (r,b,c)!=(9,127,45) or model.num_orbitals != 76:
        raise ValueError('Expected seven-bit FeMoCo Submission 21 (9,127,45)')
    n = model.num_orbitals
    X = reconstruct_x(vectors[n:].reshape(r,b,n),model.w)
    h = build_h1_prime(model.ref['h1_thc'],model.S,model.beta_1,
                       model.ref['electrons'],model.W,X)
    e = np.linalg.eigvalsh(h)
    g0 = float(model.energy_upper-model.ref['ecore']+model.ref['electrons']*model.beta_1)
    if g0 >= 0 or E_GAP_FLOOR <= 0:
        raise ValueError('A positive target-specific bound needs g0<0, gap floor>0')
    floor = math.sqrt(E_GAP_FLOOR*(-g0))
    one, two = components(model.w,model.W,e)
    measured = anchor['metrics']
    measured_rem = 2*measured['Lambda']-measured['E_gap']+g0
    np.testing.assert_allclose(measured_rem, one+two, atol=1e-8, rtol=0)
    np.testing.assert_allclose(measured['lambda_eff']**2,
                               measured['E_gap']*(-g0+one+two), atol=1e-7,rtol=0)
    a = anchor['resources']
    cap = baseline['score']/15
    results = []
    for shape in [(9,127,45), (9,111,45), (18,63,23)]:
        cost = heuristic_costs(n,*shape,7)
        q = cost['qubits'] + 35
        temporary_cap = 128 - (n+shape[0]*shape[1]-1).bit_length() - 35
        assert cost['temporary_qubits'] >= temporary_cap
        t = cost['toffoli']
        budget = (cap/(floor*q)-t)/2
        results.append({'shape':list(shape),'J':5,'beta':7,'Q':q,
                        'heuristic_T':t,'lookup_budget_strictly_less_than':budget,
                        'integer_lookup_cap_per_pass':math.ceil(budget)-1})
    t0,q0 = a['toffoli'],a['qubits']
    output = {
        'system': 'Fixed FeMoCo target and fixed shifts only; not a new candidate or score.',
        'g0_Ha':g0,'gap_strict_lower_Ha':E_GAP_FLOOR,'lambda_eff_strict_lower':floor,
        'anchor_one_body_remainder':one,'anchor_two_body_remainder':two,
        'anchor_direct_remainder':measured_rem,'anchor_lambda_eff':measured['lambda_eff'],
        'max_fractional_cost_cut_at_fixed_TQ':1-floor/measured['lambda_eff'],
        'needed_lambda_eff_at_fixed_TQ_for_15x':cap/(q0*t0),
        'max_speedup_at_fixed_TQ':baseline['score']/(floor*t0*q0),
        'absolute_gate_budgets':results,
    }
    print(json.dumps(output,indent=2))
if __name__=='__main__':
    main()
