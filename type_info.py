interaction_ranges = [None, None, {'n_coef': [i for i in range(1, 11)],
                                    'bind_const': [i for i in range(1, 101, 1)],
                                    'suf_nec_inh': [0, 1, 2]}]
agent_ranges = [None, {'max_rate': [i/100. for i in range(1, 11)],
                            'decay_rate': [i/10. for i in range(1, 11)]}]

default_names = {'generic': ['X','Y','Z','U','V', 'W', 'Q', 'R', 'S', 'T'], 'therapy': ['S' + str(i) for i in range(100)], 'environment': ['E' + str(i) for i in range(100)]}

int_hash = ['dir', 'ma', 'hill']
agent_hash = ['tf']