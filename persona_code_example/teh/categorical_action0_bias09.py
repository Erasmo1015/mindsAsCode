def choose(problem, history):
    # Categorical contract: return a distribution over legal option actions.
    options = problem["options"]
    actions = [option["action"] for option in options]
    if len(actions) == 1:
        return {actions[0]: 1.0}
    # Prefer action 0 when available; otherwise the first action under a fixed
    # ordering (numeric ids before strings, then sorted).
    if 0 in actions:
        favored = 0
    else:
        favored = sorted(actions, key=lambda a: (isinstance(a, str), a))[0]
    others = [a for a in actions if a != favored]
    rem = 0.1 / float(len(others))
    out = {favored: 0.9}
    for a in others:
        out[a] = rem
    return out
