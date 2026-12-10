#test
from typing import NamedTuple, Union
import os
import signal

import fossil.learner as learner
import fossil.verifier as verifier
from fossil.consts import *
import fossil.consolidator as consolidator
import fossil.logger as logger
import fossil.certificate as certificate

from itertools import chain
from time import perf_counter, clock_gettime

import torch
import copy
import gc
import math
import numpy as np
import sympy as sp
from scipy import stats

from scipy.stats import beta as betaF

scenapp_log = logger.Logger.setup_logger(__name__)

class Stats(NamedTuple):
    iters: int
    N_data: int
    times: dict
    seed: int

class Result(NamedTuple):
    res: float 
    a_post_res: float
    cert: learner.LearnerNN
    stats: Stats


class SingleScenApp:
    def __init__(self, config: ScenAppConfig):
        self.config = config
        torch.set_num_threads(self.config.N_THREADS)

        self.x, self.x_map, self.domains = self._initialise_domains()
        self.S, self.S_traj, self.init_S = self._initialise_data(self.config.DATA["full_data"], self.config.DATA["states_only"]) # Needs editing
        self.certificate = self._initialise_certificate()
        self.learner = self._initialise_learner()
        self.a_priori_supps = None
        self.verifier = self._initialise_verifier() 
        self.optimizer = self._initialise_optimizer() 
        #self._pretrain_controller()
        if self.config.VERBOSE:
            logger.Logger.set_logger_level(self.config.VERBOSE)
        # Checkpointing state. The signal handler is cooperative: it only sets a flag
        # that solve() polls at the top of each outer iteration, so the (async-signal-
        # unsafe) torch.save never runs inside the handler itself.
        self._signal_save = False
        self._ckpt_path = self._resolve_ckpt_path()
        self._prev_sig_handlers = None
    
    def _pretrain_controller(self):
        num_pretrain_loops = 10000
        all_data = torch.cat([self.S["states"][key] for key in self.S["states"]])
        exp_control = torch.tensor([self.config["SYSTEM"][0].controller(0,datum) for datum in all_data])[:,None] # to mahe 2d, shouldn't be needed really
        for i in range(num_pretrain_loops):
            self.optimizer[1].zero_grad()
            nn_control = self.learner[1](all_data)
            loss = torch.norm(exp_control-nn_control, dim=1).sum()
            loss.backward()
            self.optimizer[1].step()
            if i % 100 == 0:
                print("Pretrain loss on step {}: {}".format(i,loss))



    def _initialise_domains(self):
        x = verifier.get_verifier_type(self.config.VERIFIER).new_vars(
            self.config.N_VARS
            )
        x_map = {str(x): x for x in x}
        domains = {
                    label: domain.generate_boundary(x)
                    if label in certificate.BORDERS
                    else domain.generate_domain(x)
                    for label, domain in self.config.DOMAINS.items()
                  }
        if self.config.CERTIFICATE == CertificateType.RAR:
            domains[certificate.XNF] = self.config.DOMAINS[
                                        certificate.XF
                                                ].generate_complement(x)

        scenapp_log.debug("Domains: {}".format(domains))
        return x, x_map, domains


    def _initialise_certificate(self):
        custom_certificate = self.config.CUSTOM_CERTIFICATE
        if (getattr(self.config, "PD_CONTROLLER", False)
                and self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROL):
            certificate_type = certificate.Direct_control_PD
        else:
            certificate_type = certificate.get_certificate(self.config.CERTIFICATE, custom_certificate)
        if self.config.CERTIFICATE == certificate.CertificateType.STABLESAFE:
            raise ValueError("StableSafe not compatible with default CEGIS")
        return certificate_type(self.domains, self.config)


    def _initialise_learner(self):
         
         V = learner.DissV(
            self.config.N_VARS,
            self.certificate.learn,
            self.config.N_HIDDEN_NEURONS["V"],
            activation=self.config.ACTIVATION["V"],
            bias=self.certificate.bias,
            config=self.config,
            )
         if self.config.CERTIFICATE == certificate.CertificateType.DISSIPATIVITY:
            Q = learner.DissQ(
               self.config.N_VARS,
               self.certificate.learn,
               self.config.N_HIDDEN_NEURONS["Q"],
               activation=self.config.ACTIVATION["Q"],
               bias=self.certificate.bias,
               config=self.config,
                               )
            S = learner.DissS(
               self.config.N_VARS,
               self.config.CONTROL_VARS,
               self.certificate.learn,
               self.config.N_HIDDEN_NEURONS["S"],
               activation=self.config.ACTIVATION["S"],
               bias=self.certificate.bias,
               config=self.config,
                               )
            R = learner.DissR(
               self.config.N_VARS,
               self.config.CONTROL_VARS,
               self.certificate.learn,
               self.config.N_HIDDEN_NEURONS["R"],
               activation=self.config.ACTIVATION["R"],
               bias=self.certificate.bias,
               config=self.config,
                               )
            L = learner.DissS(
               self.config.N_VARS,
               self.config.N_VARS,
               self.certificate.learn,
               self.config.N_HIDDEN_NEURONS["L"],
               activation=self.config.ACTIVATION["L"],
               bias=self.certificate.bias,
               config=self.config,
                               )
            return (V, Q, S, R, L)
         elif self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROL:
            if getattr(self.config, "PD_CONTROLLER", False):
                u = learner.PDController(
                   self.config.N_VARS,
                   self.certificate.learn,
                   self.config.N_HIDDEN_NEURONS["u"],
                   activation=self.config.ACTIVATION["u"],
                   bias=self.certificate.bias,
                   config=self.config,
                               )
                return (V, u)
            u = learner.Controller(
               self.config.N_VARS,
               self.config.CONTROL_VARS,
               self.certificate.learn,
               self.config.N_HIDDEN_NEURONS["u"],
               activation=self.config.ACTIVATION["u"],
               bias=self.certificate.bias,
               config=self.config,
                               )
            if self.config.CERTIFY_FROZEN:
                V3 = self._create_V3()
                return (V, u, V3)
            return (V, u)
         elif self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLBARR:
            u = learner.Controller(
               self.config.N_VARS,
               self.config.CONTROL_VARS,
               self.certificate.learn,
               self.config.N_HIDDEN_NEURONS["u"],
               activation=self.config.ACTIVATION["u"],
               bias=self.certificate.bias,
               config=self.config,
                               )
            if self.config.CERTIFY_FROZEN:
                V3 = self._create_V3()
                return (V, u, V3)
            return (V, u)
         elif self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLRWA:
            u = learner.Controller(
               self.config.N_VARS,
               self.config.CONTROL_VARS,
               self.certificate.learn,
               self.config.N_HIDDEN_NEURONS["u"],
               activation=self.config.ACTIVATION["u"],
               bias=self.certificate.bias,
               config=self.config,
                               )
            if self.config.CERTIFY_FROZEN:
                V3 = self._create_V3()
                return (V, u, V3)
            return (V, u)
         else:
            raise NotImplementedError

    def _create_V3(self):
        n_hidden = self.config.N_HIDDEN_NEURONS.get("V3", self.config.N_HIDDEN_NEURONS["V"])
        acts = self.config.ACTIVATION.get("V3", self.config.ACTIVATION["V"])
        return learner.DissV(
            self.config.N_VARS,
            self.certificate.learn,
            n_hidden,
            activation=acts,
            bias=self.certificate.bias,
            config=self.config,
        )

    def _initialise_verifier(self):
        num_params = sum(sum(p.numel() for p in l.parameters() if p.requires_grad) for l in self.learner)

        verifier_type = verifier.get_verifier_type(self.config.VERIFIER)
        verifier_instance = verifier_type(
                    self.config.N_VARS,
                    self.config.BETA,
                    self.config.N_DATA,
                    num_params,
                    self.config.VERBOSE,
                            )
        return verifier_instance


    def _initialise_data(self, traj_data, state_data):
        lumped_data = {key: torch.tensor(np.concatenate(traj_data[key], axis=-1), dtype=torch.float32 ) for key in traj_data} 
        #lumped_data["g_vals"] = torch.tensor(np.stack(traj_data["g_vals"]), dtype=torch.float32)
        inits = np.stack(traj_data["states"])[:,:,0]
        traj_inds = []
        curr_ind = 0
        for elem in traj_data["times"]:
            if type(elem) is not np.float64:
                elem_len = len(elem)
            else:
                elem_len = 1
            traj_inds.append((curr_ind, curr_ind+elem_len))
            curr_ind += elem_len

        # Precompute traj start boundaries for O(log n) traj lookup via searchsorted
        # (replaces the per-sample linear scan `if ind in range(*index)` over trajectories).
        traj_starts = np.array([s for s, _ in traj_inds], dtype=np.int64)
        n_trajs = len(traj_inds)

        domained_data = {"states":{},"times":{},"derivs":{}, "indices":{}, "f":{}, "g":{}}
        max_len = len(traj_data["times"][0])
        states_all = lumped_data["states"]            # (n_dims, total_samples)
        total_samples = states_all.shape[1]
        for key in self.config.DOMAINS:
            domain = self.config.DOMAINS[key]
            # Initialise sub-entries to empty lists to match original semantics when a domain
            # has no contained trajectory points (downstream code does len(Sdot[key]) etc.).
            domained_data["derivs"][key] = []
            domained_data["times"][key] = []
            domained_data["f"][key] = []
            domained_data["g"][key] = []
            # Vectorised containment check over the whole batch at once (replaces the
            # per-sample Python loop with one domain.check_containment call).
            contained = domain.check_containment(states_all.T)  # (total_samples,) bool
            contained = contained.bool() if hasattr(contained, 'bool') else torch.as_tensor(contained).bool()
            contained_inds = torch.where(contained)[0].numpy()  # global sample indices, sorted
            domained_data["indices"][key] = [torch.ones(max_len, dtype=torch.int32) * (-1) for _ in traj_inds]

            if contained_inds.shape[0] > 0:
                # Map each contained sample to its trajectory via searchsorted on starts.
                traj_of = np.searchsorted(traj_starts, contained_inds, side='right') - 1
                # Running counter per traj (local position within each traj's contained samples).
                traj_counts = np.zeros(n_trajs, dtype=np.int64)
                for p, ind in enumerate(contained_inds):
                    t = traj_of[p]
                    domained_data["indices"][key][t][traj_counts[t]] = p
                    traj_counts[t] += 1
                # Gather the contained slices in order.
                domained_data["states"][key] = states_all[:, contained_inds].T
                domained_data["derivs"][key] = lumped_data["derivs"][:, contained_inds].T
                domained_data["times"][key] = lumped_data["times"][contained_inds]
                domained_data["f"][key] = lumped_data["f_vals"][:, contained_inds].T
                domained_data["g"][key] = lumped_data["g_vals"][:, :, contained_inds].permute(2, 0, 1)
                if key in state_data:
                    domained_data["states"][key] = torch.cat((domained_data["states"][key], state_data[key]))
            else:
                domained_data["states"][key] = state_data[key]
            # Replace remaining -1 sentinels in each traj's index array with index[0]
            # (matches the original: `index[index==-1] = index[0]`).
            new_inds = []
            for index in domained_data["indices"][key]:
                index[index==-1] = index[0]
                new_inds.append(index)
            domained_data["indices"][key] = new_inds

        return domained_data, traj_data, inits


    def _initialise_optimizer(self):
        #return torch.optim.SGD(
        optimizers = []
        for i, l in enumerate(self.learner):
            lr = self.config.LEARNING_RATE[i] if i < len(self.config.LEARNING_RATE) else self.config.LEARNING_RATE[0]
            optimizers.append(torch.optim.AdamW(
                [{"params": l.parameters()}], # Might need to change this to consider controller parameters
                lr=lr,
                ))
        return optimizers
        #return (torch.optim.AdamW(
        #        [{"params": l.parameters()}], # Might need to change this to consider controller parameters
        #        lr=self.config.LEARNING_RATE,
        #        ) for l in self.learner)


    def a_post_verify(self, certs, n_data):
        state_data = self.config.DATA["states_only"]
        torch.manual_seed(clock_gettime(0))      #allows different samples when running in parallel
        try:
            test_data = self.config.DOMAINS["init"]._generate_data(n_data)()
        except KeyError:
            test_data = self.config.DOMAINS["lie"]._generate_data(n_data)()
        
        def control(t, x):
            x = torch.tensor(x,dtype=torch.float32)
            _u_min = certs[1].u_min
            _u_max = certs[1].u_max
            if len(x.shape) == 1:
                return np.clip(certs[1](x.unsqueeze(1).T).detach().numpy(), _u_min, _u_max)
            else:
                return np.clip(certs[1](x.unsqueeze(2).mT).detach().numpy(), _u_min, _u_max)

        new_systems = [self.config.SYSTEM[0].__new__(self.config.SYSTEM[0].__class__) for i in test_data]
        for sys in new_systems:
            sys.__init__()
            sys.controller = control
        _t_gen = perf_counter()
        all_test_data = [sys.generate_trajs(np.expand_dims(test_datum,0)) for sys, test_datum in zip(new_systems, test_data)]
        scenapp_log.info("a_post_verify generate_trajs: {:.3f}s ({} trajs)".format(
            perf_counter() - _t_gen, len(test_data)))
        
        #all_data = [system.generate_trajs(np.expand_dims(init_datum,0)) for system, init_datum in zip(self.config.SYSTEM, self.init_S)]
    
        times =  [datum[0][0] for datum in all_test_data]
        states = [datum[1][0] for datum in all_test_data]
        derivs = [datum[2][0] for datum in all_test_data]
        f_vals = [datum[3][0] for datum in all_test_data]
        g_vals = [datum[4][0] for datum in all_test_data]
        
        #new_traj_data = {"times":times,"states":states,"derivs":derivs, "f_vals":f_vals, "g_vals":g_vals}        
       # data = {"states_only": None, "full_data": {"times":all_test_data[0],"states":all_test_data[1],"derivs":all_test_data[2]}}
        data = {"states_only": None, "full_data": {"times":times,"states":states,"derivs":derivs, "f_vals":f_vals, "g_vals":g_vals}}
        #data = {"states_only": None, "full_data": {"times":all_test_data[0],"states":all_test_data[1],"derivs":all_test_data[2], "f_vals":all_test_data[3], "g_vals":all_test_data[4]}}
        num_violations, true_violations = self.certificate.get_violations(certs, data["full_data"], state_data)
        k = num_violations
        k = true_violations # use this for direct property validation
        beta_bar = self.config.BETA[0]
        N = n_data
        d = 1
        eps = betaF.ppf(1-beta_bar, k+d, N-(d+k)+1) 
        print("Direct Property scenario approach risk: {:.5f}".format(eps))
        print("Certificate violation rate: {:.3f}".format(num_violations/n_data))
        print("Property violation rate: {:.3f}".format(true_violations/n_data))
        return eps

    def update_controller(self, state):
        
        if self.config.CERTIFICATE == certificate.CertificateType.DISSIPATIVITY:
        
            def diss_control(t, x):
                x = torch.tensor(x,dtype=torch.float32)
                if len(x.shape) == 1:
                    R = state["best_net"][3](x.unsqueeze(1).T).detach()
                    return (-torch.inverse(R)@state["best_net"][2](x.unsqueeze(1).T)).detach().numpy()
                else:
                    R = state["best_net"][3](x.unsqueeze(2).mT).detach()
                    return (-torch.bmm(torch.inverse(R),state["best_net"][2](x.unsqueeze(2).mT))).detach().numpy()

            for sys in self.config.SYSTEM:
                sys.controller = diss_control
        elif (self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROL or self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLBARR) or self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLRWA:

            def control(t, x):
                x = torch.tensor(x,dtype=torch.float32)
                
                #controls = torch.arange(self.u_min,self.u_max,0.01).
                #nexts_spaced = (self.f.mT+torch.bmm(self.g.mT, torch.arange(self.u_min,self.u_max,0.01).unsqueeze(0).repeat(1,1,1))).mT
                #V_next_min_space_ind = state["best_net"][0](nexts_spaced.flatten(0,1)).reshape(g_samples.shape[0],-1).min(axis=1)[1]
                #return controls[V_next_min_space_ind]
                # NOTE: previously referenced V_next_min_space here, which was never defined
                # (UnboundLocalError). The commented-out space-search above would have computed
                # it; the direct-NN return below doesn't need it.

                _u_min = state["best_net"][1].u_min
                _u_max = state["best_net"][1].u_max
                if len(x.shape) == 1:
                    return np.clip(state["best_net"][1](x.unsqueeze(1).T).detach().numpy(), _u_min, _u_max)
                else:
                    return np.clip(state["best_net"][1](x.unsqueeze(2).mT).detach().numpy(), _u_min, _u_max)

            for sys in self.config.SYSTEM:
                sys.controller = control
        else:
            return state
        _t_gen = perf_counter()
        all_data = [system.generate_trajs(np.expand_dims(init_datum,0)) for system, init_datum in zip(self.config.SYSTEM, self.init_S)]
        scenapp_log.info("update_controller generate_trajs: {:.3f}s ({} trajs)".format(
            perf_counter() - _t_gen, len(self.init_S)))
    
        times =  [datum[0][0] for datum in all_data]
        states = [datum[1][0] for datum in all_data]
        derivs = [datum[2][0] for datum in all_data]
        f_vals = [datum[3][0] for datum in all_data]
        g_vals = [datum[4][0] for datum in all_data]
        
        new_traj_data = {"times":times,"states":states,"derivs":derivs, "f_vals":f_vals, "g_vals":g_vals}        
        #import pdb; pdb.set_trace()
        #if state["learners"][0](new_traj_data["states"]).min() < state["learners"][0](self.S_traj["states"]).min(): 
        self.S, self.S_traj, _ = self._initialise_data(new_traj_data, self.config.DATA["states_only"]) # Needs editing
        # Trajectories now come from the NN controller (not the initial reference
        # controller): supp_acc is a valid freeze signal from here on.
        self._ctrl_data = True
        del all_data, times, states, derivs, f_vals, g_vals, new_traj_data
        self._release_cpu_heap()
        
        state[ScenAppStateKeys.S] = self.S["states"]
        state[ScenAppStateKeys.S_dot] = self.S["derivs"]
        state[ScenAppStateKeys.S_traj] = self.S_traj["states"]
        state[ScenAppStateKeys.S_traj_dot] =  self.S_traj["derivs"]
        state[ScenAppStateKeys.S_inds] =  self.S["indices"]
        state[ScenAppStateKeys.times] = self.S["times"]
        state[ScenAppStateKeys.f] = self.S["f"]
        state[ScenAppStateKeys.g] = self.S["g"]

        if self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROL:
            acc = sum([any(self.config.DOMAINS[DomainNames.XG.value].check_containment(torch.tensor(traj.T))) for traj in self.S_traj["states"]])/ len(self.S_traj["states"]) * 100
        elif self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLBARR:
            acc = (1-sum([any(self.config.DOMAINS[DomainNames.XU.value].check_containment(torch.tensor(traj.T))) for traj in self.S_traj["states"]])/ len(self.S_traj["states"])) * 100
        elif self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLRWA:
            acc = sum([any(self.config.DOMAINS[DomainNames.XG.value].check_containment(torch.tensor(traj.T))) and not any(self.config.DOMAINS[DomainNames.XU.value].check_containment(torch.tensor(traj.T))) for traj in self.S_traj["states"]])/ len(self.S_traj["states"]) * 100
            #acc = (1-sum([any(self.config.DOMAINS[DomainNames.XU.value].check_containment(torch.tensor(traj.T))) for traj in self.S_traj["states"]])/ len(self.S_traj["states"])) * 100
        scenapp_log.info("Controller accuracy: {:.5f}%".format(acc))
        scenapp_log.info(self.S_traj["states"][-1].T)
        
        #print(self.S_traj["states"][-1].T)
        #if acc > 99:
        #    import pdb; pdb.set_trace()
        return state

    def discard(self, state):
        # Discard all samples that were of support for last run...
        # Could discard just the current worst case for better guarantees but worse performance
        # Could probably do this by just discarding last support sample...
        
        traj_data = self.config.DATA["full_data"]
        if not self.config.CONVEX_NET:
            if len(state["discarded"]) == 0:
                state["discarded"] = state["supps"]
                self.remaining_inds = list(set(range(len(traj_data["states"])))-state["discarded"])
            else:
                to_remove = set()
                for new_disc in state["supps"]:
                    actual_ind = self.remaining_inds[new_disc]
                    state["discarded"].add(actual_ind)
                    to_remove.add(actual_ind)
                if len(to_remove) == len(self.remaining_inds):
                    print("removed all samples, maintaining final support samples")
                    return state
                self.remaining_inds=list(set(self.remaining_inds)-to_remove)
            state["supps"] = set()
        new_traj_inds = self.remaining_inds
        new_traj_data = {}
        for key in traj_data:
            new_traj_data[key] = [traj_data[key][ind] for ind in new_traj_inds]
            self.S, self.S_traj, self.init_S = self._initialise_data(new_traj_data, self.config.DATA["states_only"]) # Needs editing
        
        state[ScenAppStateKeys.S] = self.S["states"]
        state[ScenAppStateKeys.S_dot] = self.S["derivs"]
        state[ScenAppStateKeys.S_traj] = self.S_traj["states"]
        state[ScenAppStateKeys.S_traj_dot] =  self.S_traj["derivs"]
        state[ScenAppStateKeys.S_inds] =  self.S["indices"]
        state[ScenAppStateKeys.times] = self.S["times"]
        state[ScenAppStateKeys.f] = self.S["f"]
        state[ScenAppStateKeys.g] = self.S["g"]
        return state

    def est_disc_gap(self, state):
        # Would be better off adding this to the loss function, but this works OK.
        # Adding to loss function would likely be quite slow...

        t_max = max([elem.max() for elem in state[ScenAppStateKeys.times].values() if type(elem) is not list])
        state_data = np.hstack(state[ScenAppStateKeys.S_traj])
        next_data = np.hstack(state[ScenAppStateKeys.S_traj_dot])
        times = np.hstack(self.S_traj["times"])

        valid_inds = torch.where(self.config.DOMAINS["lie"].check_containment(torch.Tensor(state_data.T)))
        state_data = state_data[:,valid_inds[0]]
        next_data = next_data[:,valid_inds[0]]
        times = times[valid_inds[0]]
        inds = np.arange(0, len(valid_inds[0]))

        M_f = 0
        M_v = 0
    
        M = 10
        N = 1000
        alpha = 0.1
        psi_f = []
        psi_v = []
        for i in range(M):
            max_s_f = 0
            max_s_v = 0
            for j in range(N):
                poss_inds = [[]]
                while len(poss_inds[0]) <= 1:
                    ind  =np.random.choice(inds)
                    x = state_data[:,[ind]]
                    poss_inds = np.where(np.linalg.norm(state_data-state_data[:,[ind]],axis=0)<alpha)
                y_ind = ind
                while y_ind == ind:
                    y_ind = np.random.choice(poss_inds[0])
                y = state_data[:,[y_ind]]
                _, grad = state[ScenAppStateKeys.best_net].compute_net_gradnet(torch.Tensor(np.hstack([x,y]).T))  
                s_v = np.linalg.norm(grad[0].detach().numpy()-grad[1].detach().numpy())/np.linalg.norm(x-y)
                
                x_tau = next_data[:, [ind]]
                y_tau = next_data[:, [y_ind]]
                tau = np.min([times[ind], times[y_ind]])
                if self.config.TIME_DOMAIN == TimeDomain.CONTINUOUS: 
                    s_f = np.linalg.norm((x_tau-x-y_tau+y)/tau)/np.linalg.norm(x-y)
                else:
                    s_f = np.linalg.norm(x_tau-y_tau)/np.linalg.norm(x-y)
                max_s_f = max(s_f,max_s_f)
                max_s_v = max(s_v,max_s_v)
                M_f = max(M_f, np.linalg.norm((y_tau-y)/times[y_ind]))
                M_f = max(M_f, np.linalg.norm((x_tau-x)/times[ind]))

                M_v = max(M_v, np.linalg.norm(grad[0].detach().numpy()))
                M_v = max(M_v, np.linalg.norm(grad[1].detach().numpy()))
            psi_f.append(-max_s_f)
            psi_v.append(-max_s_v)
        _, _, L_f, _ = stats.exponweib.fit(psi_f)
        L_f = -L_f
        _, _, L_v, _ = stats.exponweib.fit(psi_v)
        L_v = -L_v
        delta = (t_max)*M_f*(M_v*L_f+M_f*L_v)
        return delta

    def solve(self) -> Result:
        converge_tol = 1e-4
        Sdot = self.S["derivs"]
        S = self.S["states"]
        S_inds = self.S["indices"]
        S_traj = self.S_traj
        times = self.S["times"]
        f = self.S["f"]
        g = self.S["g"]
        # Initialize CEGIS state
        state = self.init_state(Sdot, S, S_traj, S_inds, times, f, g)
        # Track the (flattened, detached) parameter vector of the best net so we can detect when
        # the network has actually stopped changing between outer iterations. Once the net has
        # converged and best_loss <= margin, an additional learn loop has effectively confirmed
        # that controller + certificate together give zero loss, and we can verify.
        param_vec = torch.cat([p.detach().flatten() for l in state["best_net"] for p in l.parameters()])

        # Reset timers for components
        for l in self.learner:
            l.get_timer().reset()
        
        state["net_dot"] = self.learner[0].nn_dot
        iters = 0
        stop = False
        N_data = self.config.N_DATA
        n_test_data = self.config.N_TEST_DATA
        old_loss = float("Inf")
        old_best = float("Inf")
        if self.config.CONVEX_NET:
            state["supps"] = {"active":0,"relaxed":0}
        else:
            state["supps"] = set()
        state["supp_len"] = self.a_priori_supps
        start_switch = False
        margin = self.config.MARGIN
        # V3's verification margin: must match the margin baked into V3's loss (certificate.py).
        margin_v3 = self.config.V3_MARGIN if self.config.V3_MARGIN is not None else self.config.MARGIN
        controller_training = True  # NN controller trains until the compression-set property gate freezes it
        j = 5
        old_nets = copy.deepcopy(self.learner)
        reverted=False
        # NOTE: do NOT call update_controller here — it would replace the initial (reference)
        # trajectories with random-controller trajectories before the CEGIS loop starts.
        # Resume: load a prior checkpoint (if any) before entering the loop. A resumed run
        # gets a FRESH time budget (start_time = now), so total compute across PBS jobs can
        # exceed SCENAPP_MAX_TIME_S — this is what lets the search outlive a single 72h job.
        resumed_ckpt = self._load_checkpoint()
        if resumed_ckpt is not None:
            state = self._apply_resume(state, resumed_ckpt)
            iters = resumed_ckpt["iters"]
            old_loss = resumed_ckpt["old_loss"]
            old_best = resumed_ckpt["old_best"]
            param_vec = resumed_ckpt["param_vec"]
            old_nets = copy.deepcopy(state["best_net"])
        start_time = perf_counter()
        self._install_signal_handlers()
        #for param in self.learner[1].parameters():
        #    param.requires_grad=False
        while not stop:
            if self._signal_save:
                scenapp_log.warning("Checkpointing on signal then exiting")
                self._save_checkpoint(
                    self._build_checkpoint(state, iters, old_loss, old_best, param_vec,
                                            perf_counter() - start_time),
                    tag="signal")
                stop = True
                state[ScenAppStateKeys.bounds] = None
                break
            if perf_counter() - start_time > self.config.SCENAPP_MAX_TIME_S:
                scenapp_log.warning("Out of time (SCENAPP_MAX_TIME_S={})".format(self.config.SCENAPP_MAX_TIME_S))
                # Checkpoint before exiting so a fresh PBS job can resume past the time limit.
                self._save_checkpoint(
                    self._build_checkpoint(state, iters, old_loss, old_best, param_vec,
                                            perf_counter() - start_time),
                    tag="time")
                stop = True
                state[ScenAppStateKeys.bounds] = None
                break
            scenapp_log.debug("\033[1m Learner \033[0m")
            # Maybe switching is a good idea???

            #if start_switch:
            #    if j == 0:
            #        state["parallel"] = False
            #    elif j == 10:
            #        state["parallel"] = True
            #        j= 0
            #        start_switch = False
            #    j += 1
            
            #if iters % 2:
            #    for param in self.learner[0].parameters():
            #        param.requires_grad=False
            #    for param in self.learner[1].parameters():
            #        param.requires_grad=True
            #else:
            #    for param in self.learner[1].parameters():
            #        param.requires_grad=False
            #    for param in self.learner[0].parameters():
            #        param.requires_grad=True
            # Controller freeze gate (compression-set-only signals):
            # - CERTIFY_FROZEN: freeze when all support trajectories reach the goal on
            #   controller-generated data (supp_acc_valid excludes the initial
            #   reference trajectories). V3 is NOT a freeze condition: after freezing
            #   it keeps training on the stationary target and only gates verification.
            # - Unfreeze when a support trajectory fails the property: the CEGIS
            #   support dynamics pull non-satisfying trajectories into the compression
            #   set, so supp_acc < 100 means the controller is no longer property-good.
            # - Otherwise: freeze when trajectories reach goal
            if self.config.CERTIFY_FROZEN:
                j+=1
                v3_bl = state.get("best_loss", float('inf'))
                v3_val = v3_bl.item() if isinstance(v3_bl, torch.Tensor) else v3_bl
                supp_acc = state.get("supp_acc", 0.0)
                supp_acc_valid = state.get("supp_acc_valid", False)
                if iters > 0 and supp_acc_valid and supp_acc >= 100.0:
                    j=0
                    if controller_training:
                        for param in self.learner[1].parameters():
                            param.requires_grad = False
                        scenapp_log.info("Controller update off (supp-acc={:.1f}%, V3={:.6f})".format(supp_acc, v3_val))
                        controller_training = False
                elif iters == 0 or (not controller_training and supp_acc < 100.0):
                    if not controller_training:
                        for param in self.learner[1].parameters():
                            param.requires_grad = True
                        scenapp_log.info("Controller update on (supp-acc={:.1f}%)".format(supp_acc))
                    controller_training = True
            else:
                if iters > 0:
                    trajs = self.S_traj["states"]
                    if self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROL:
                        xg = self.config.DOMAINS[DomainNames.XG.value]
                        converged = all(any(xg.check_containment(torch.tensor(t.T))) for t in trajs)
                    elif self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLBARR:
                        xu = self.config.DOMAINS[DomainNames.XU.value]
                        converged = all(not any(xu.check_containment(torch.tensor(t.T))) for t in trajs)
                    elif self.config.CERTIFICATE == certificate.CertificateType.DIRECTCONTROLRWA:
                        xg = self.config.DOMAINS[DomainNames.XG.value]
                        xu = self.config.DOMAINS[DomainNames.XU.value]
                        converged = all(any(xg.check_containment(torch.tensor(t.T)))
                                        and not any(xu.check_containment(torch.tensor(t.T))) for t in trajs)
                    else:
                        converged = False
                else:
                    converged = False

                if converged:
                    for param in self.learner[1].parameters():
                        param.requires_grad=False
                    scenapp_log.info("Controller update off")
                    controller_training = False
                else:
                    for param in self.learner[1].parameters():
                        param.requires_grad=True
                    scenapp_log.info("Controller update on")
                    controller_training = True

            outputs = self.learner[0].get(**state)
            state = {**state, **outputs}
            # When CERTIFY_FROZEN, state["best_loss"] is V3's loss and v1_best_loss is V1's.
            # V1's loss gates controller updates and convergence; V3 gates controller freeze.
            v1_loss = state.get(ScenAppStateKeys.v1_best_loss, state["best_loss"]) if self.config.CERTIFY_FROZEN else state["best_loss"]
            #if old_best < state["best_loss"] and state["best_loss"]>margin:
            if False:
                print("Increased loss, reverting")
                state["best_loss"] = old_best
                self.learner = copy.deepcopy(old_nets)
                state["best_net"] = copy.deepcopy(old_nets)
                reverted=True
            else:
                old_best = v1_loss
                del old_nets  # free previous deepcopy before creating new one
                old_nets = copy.deepcopy(state["best_net"])
                reverted=False

            if v1_loss > margin:
                scenapp_log.info("V1 best loss: {:.10f}".format(v1_loss if not isinstance(v1_loss, torch.Tensor) else v1_loss.item()))
            else:
                scenapp_log.info("V1 best loss below margin")
            if self.config.CERTIFY_FROZEN:
                v3_bl = state["best_loss"]
                v3_val = v3_bl.item() if isinstance(v3_bl, torch.Tensor) else v3_bl
                if getattr(self.config, "PD_CONTROLLER", False):
                    scenapp_log.info("Certificate best loss: {:.10f}".format(v3_val))
                else:
                    scenapp_log.info("V3 best loss: {:.10f}".format(v3_val))
            if isinstance(old_best, (int, float)):
                scenapp_log.info("Previous V1 best: {:.10f}".format(old_best))
            else:
                scenapp_log.info("Previous V1 best: {:.10f}".format(old_best.item()))
            new_param_vec = torch.cat([p.detach().flatten() for l in state["best_net"] for p in l.parameters()])
            param_delta = (new_param_vec - param_vec).norm().item()
            scenapp_log.debug("Param delta (rel): {:.6e} / {:.6e}".format(param_delta, self.config.CONVERGE_TOL * (param_vec.norm().item() + 1e-12)))
            param_vec = new_param_vec

            if v1_loss <= margin and controller_training:
                scenapp_log.info("Updating controller")
                state = self.update_controller(state)

            state["supps"] = state["supps"].union(outputs["new_supps"])

            if self.config.CERTIFY_FROZEN and not self.config.CONVEX_NET:
                # Compression-set-only freeze signal: goal-reach of support trajectories.
                # Computed AFTER update_controller so supports and trajectories come from
                # the same data snapshot (the merge above unions new_supps from the
                # learner's just-finished run). This makes iter 0's supp_acc reflect the
                # NN-controller trajectories (post-update), never the initial stab_control
                # data which reaches the goal by construction. The provenance flag
                # (_ctrl_data) is a safety net for the case where update_controller did
                # not fire (V1 above margin, data still initial). Consults only
                # compression-set data, so no extra epsilon is due.
                supp_trajs = set(state["supps"])
                trajs = state[ScenAppStateKeys.S_traj]
                xg = self.config.DOMAINS[DomainNames.XG.value]
                if supp_trajs:
                    supp_acc = 100.0 * sum(
                        1 for tj in supp_trajs
                        if 0 <= tj < len(trajs) and any(xg.check_containment(torch.tensor(trajs[tj].T)))
                    ) / len(supp_trajs)
                else:
                    supp_acc = 0.0
                state["supp_acc"] = supp_acc
                state["supp_acc_valid"] = getattr(self, "_ctrl_data", False)
                scenapp_log.info("Support-traj accuracy: {:.5f}% ({} supps)".format(supp_acc, len(supp_trajs)))

            if not controller_training and v3_val < margin_v3:
                if self.config.CALC_DISC_GAP:
                    scenapp_log.debug("negative best loss")
                    delta = self.est_disc_gap(state)
                    if v1_loss > - delta:
                        iters += 1
                        old_loss = state["loss"]
                        old_best = v1_loss
                        scenapp_log.info("Required delta: {:.5f}".format(delta))
                        scenapp_log.info("Iteration: {}".format(iters))
                    else:
                        scenapp_log.info("Required delta: {:.5f}".format(delta))
                        scenapp_log.debug("\033[1m Verifier \033[0m")


                        outputs = self.verifier.get(**state)
                        state = {**state, **outputs}

                        print("Epsilon: {:.5f}".format(state[ScenAppStateKeys.bounds]))
                        stop = self.process_certificate(S, state, iters)

                else:
                    scenapp_log.debug("\033[1m Verifier \033[0m")


                    outputs = self.verifier.get(**state)
                    state = {**state, **outputs}

                    print("Epsilon: {:.5f}".format(state[ScenAppStateKeys.bounds]))
                    stop = self.process_certificate(S, state, iters)

            elif state[ScenAppStateKeys.verification_timed_out]:
                scenapp_log.warning("Verification timed out")
                stop = True
                state[ScenAppStateKeys.bounds] = None
            elif (
                    self.config.SCENAPP_MAX_ITERS <= iters
                    ):
                scenapp_log.warning("Out of iterations")
                stop = True
                state[ScenAppStateKeys.bounds] = None
            elif v1_loss > margin and old_best - v1_loss < converge_tol:
                scenapp_log.info("Convergence reached, but failed to find valid certificate, discarding samples")
                iters += 1
                old_loss = state["loss"]
                old_best = v1_loss
                scenapp_log.info("Iteration: {}".format(iters))
                for (net, best) in zip(state[ScenAppStateKeys.net], state["best_net"]):
                    net.load_state_dict(best.state_dict())

            elif not (
                    state[ScenAppStateKeys.found]
                    or state[ScenAppStateKeys.verification_timed_out]
                    ):

                iters += 1
                old_loss = state["loss"]
                old_best = v1_loss
                scenapp_log.info("Iteration: {}".format(iters))
            if state["loss"].item() == 0:
                scenapp_log.info("Zero Current Loss")
            else:
                scenapp_log.info("Current loss: {:.10f}".format(state["loss"].item()))
            # Free intermediate tensors and release CPU allocator memory between outer iterations.
            del outputs
            self._release_cpu_heap()
            # Periodic checkpoint. Cheap relative to the ~minutes-long outer iteration, and
            # gives a recent recovery point if PBS kills the job between time-limit checkpoints.
            if (self._ckpt_path is not None
                    and self.config.CHECKPOINT_EVERY > 0
                    and iters > 0
                    and iters % self.config.CHECKPOINT_EVERY == 0):
                self._save_checkpoint(
                    self._build_checkpoint(state, iters, old_loss, old_best, param_vec,
                                            perf_counter() - start_time),
                    tag="periodic")
        self._restore_signal_handlers()
        state = self.process_timers(state)

        stats = Stats(
                iters, N_data, state["components_times"], torch.initial_seed()
                )
        pre_post = perf_counter()
        a_post_eps = self.a_post_verify(state[ScenAppStateKeys.best_net], n_test_data)
        print("Direct property guarantee time: {:.5f}s".format(perf_counter()-pre_post))
        self._result = Result(state[ScenAppStateKeys.bounds], a_post_eps, state[ScenAppStateKeys.best_net], stats)
                #state[ScenAppStateKeys.net], state[ScenAppStateKeys.net_dot], n_test_data)
        # Clear unpicklable references so Result can be pickled across processes.
        # learn_method is a bound method of the certificate, which holds config → SYSTEM →
        # sys.controller (a local closure). deepcopy in learn() copied the system objects,
        # so clearing on self.config.SYSTEM isn't enough. learn_method is only needed
        # during training, not after solve() returns.
        for net in state[ScenAppStateKeys.best_net]:
            net.learn_method = None
        for sys in self.config.SYSTEM:
            sys.controller = None
        return self._result

    def init_state(self, Sdot, S, S_traj, S_inds, times, f, g):
        state = {
                ScenAppStateKeys.net: self.learner,
                ScenAppStateKeys.optimizer: self.optimizer,
                ScenAppStateKeys.S: S,
                ScenAppStateKeys.S_dot: Sdot,
                ScenAppStateKeys.S_traj: S_traj["states"],
                ScenAppStateKeys.S_traj_dot: S_traj["derivs"],
                ScenAppStateKeys.S_inds: S_inds,
                ScenAppStateKeys.f: f, 
                ScenAppStateKeys.g: g , 
                ScenAppStateKeys.times: times,
                ScenAppStateKeys.V: None,
                ScenAppStateKeys.V_dot: None,
                ScenAppStateKeys.x_v_map: self.x_map,
                ScenAppStateKeys.found: False,
                ScenAppStateKeys.verification_timed_out: False,
                ScenAppStateKeys.trajectory: None,
                ScenAppStateKeys.ENet: self.config.ENET,
                ScenAppStateKeys.best_loss: np.inf,
                ScenAppStateKeys.v1_best_loss: np.inf,
                ScenAppStateKeys.best_net: self.learner,
                ScenAppStateKeys.discarded: set(),
                ScenAppStateKeys.convex: self.config.CONVEX_NET,
                ScenAppStateKeys.discrete: self.config.TIME_DOMAIN != TimeDomain.CONTINUOUS,
                ScenAppStateKeys.parallel: self.config.PARALLEL
                }

        return state

    @staticmethod
    def _release_cpu_heap():
        # gc.collect() reclaims Python objects; torch.empty_cache() releases cached
        # allocator blocks back to the (CPU) caching allocator, and malloc_trim(0)
        # asks glibc to return freed C heap pages to the OS. torch.empty_cache only
        # exists on CUDA-enabled builds (CPU-only torch omits it), so guard the call.
        # malloc_trim is a no-op on non-glibc platforms (musl, macOS).
        gc.collect()
        if hasattr(torch, "empty_cache"):
            torch.empty_cache()
        try:
            import ctypes
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass

    # ------------------------------------------------------------------
    # Checkpoint / resume
    # ------------------------------------------------------------------
    def _resolve_ckpt_path(self):
        """Return the checkpoint file path, or None if checkpointing is disabled."""
        d = self.config.CHECKPOINT_DIR
        if not d:
            return None
        name = self.config.CHECKPOINT_NAME
        if not name:
            sys = self.config.SYSTEM
            cls = sys if isinstance(sys, type) else (sys[0] if isinstance(sys, list) else sys)
            try:
                base = type(cls).__name__
            except Exception:
                base = "scenapp"
            name = "{}_{}".format(base, self.config.CERTIFICATE.name)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "{}_latest.pt".format(name))

    def _build_checkpoint(self, state, iters, old_loss, old_best, param_vec, elapsed):
        """Collect the resumable state into a plain (picklable) dict.

        Saves live learner + optimizer state (training continues smoothly), the
        best-net snapshot, the support/discard sets, the current trajectory dataset
        (self.S / self.S_traj / self.init_S), and RNG states. self.S etc. are saved
        directly so resume is deterministic and does not re-run generate_trajs.
        """
        return {
            "iters": iters,
            "old_loss": float(old_loss) if hasattr(old_loss, "item") else float(old_loss),
            "old_best": float(old_best) if hasattr(old_best, "item") else float(old_best),
            "best_loss": float(state["best_loss"]) if hasattr(state["best_loss"], "item") else float(state["best_loss"]),
            "v1_best_loss": float(state.get(ScenAppStateKeys.v1_best_loss, state["best_loss"])) if hasattr(state.get(ScenAppStateKeys.v1_best_loss, state["best_loss"]), "item") else float(state.get(ScenAppStateKeys.v1_best_loss, state["best_loss"])),
            "param_vec": param_vec.detach().cpu().clone() if torch.is_tensor(param_vec) else param_vec,
            "supps": state["supps"],
            "supp_acc": state.get("supp_acc", 0.0),
            "supp_acc_valid": state.get("supp_acc_valid", False),
            "discarded": state["discarded"],
            "elapsed": elapsed,
            "learner_states": [l.state_dict() for l in self.learner],
            "optimizer_states": [o.state_dict() for o in self.optimizer],
            "best_net_states": [n.state_dict() for n in state["best_net"]],
            # self.S is a dict of dicts of tensors; self.S_traj is the raw traj_data
            # dict (lists of numpy arrays). Both are picklable by torch.save.
            "S": self.S,
            "S_traj": self.S_traj,
            "init_S": self.init_S,
            "torch_rng": torch.get_rng_state(),
            "np_rng": np.random.get_state(),
            "config_fields": {
                "CERTIFICATE": getattr(self.config.CERTIFICATE, "name", str(self.config.CERTIFICATE)),
                "N_VARS": self.config.N_VARS,
            },
        }

    def _save_checkpoint(self, ckpt, tag=""):
        """Atomically write a checkpoint to self._ckpt_path (temp file + os.replace)."""
        if not self._ckpt_path:
            return
        try:
            tmp = self._ckpt_path + ".tmp"
            torch.save(ckpt, tmp)
            os.replace(tmp, self._ckpt_path)
            scenapp_log.info("Checkpoint saved{}: {} (iter {})".format(
                " [{}]".format(tag) if tag else "", self._ckpt_path, ckpt["iters"]))
        except Exception as e:
            scenapp_log.warning("Checkpoint save failed: {}".format(e))

    def _load_checkpoint(self):
        if not self.config.RESUME_PATH:
            return None
        if not os.path.exists(self.config.RESUME_PATH):
            raise FileNotFoundError("RESUME_PATH not found: {}".format(self.config.RESUME_PATH))
        ckpt = torch.load(self.config.RESUME_PATH, map_location="cpu", weights_only=False)
        scenapp_log.info("Resumed from {} (iter {}, best_loss={:.10f}, elapsed={:.1f}s)".format(
            self.config.RESUME_PATH, ckpt["iters"], ckpt["best_loss"], ckpt["elapsed"]))
        return ckpt

    def _apply_resume(self, state, ckpt):
        """Restore learner/optimizer/best-net/data/RNG/state into a resumed run."""
        # Live training nets + optimizer moments.
        for l, sd in zip(self.learner, ckpt["learner_states"]):
            l.load_state_dict(sd)
        for o, sd in zip(self.optimizer, ckpt["optimizer_states"]):
            o.load_state_dict(sd)
        # best_net is a separate deepcopy of the learner with the best snapshot loaded.
        best_nets = copy.deepcopy(self.learner)
        for n, sd in zip(best_nets, ckpt["best_net_states"]):
            n.load_state_dict(sd)
        state["best_net"] = best_nets
        # Scenario-approach bookkeeping.
        state["supps"] = ckpt["supps"]
        if "supp_acc" in ckpt:
            state["supp_acc"] = ckpt["supp_acc"]
        if "supp_acc_valid" in ckpt:
            state["supp_acc_valid"] = ckpt["supp_acc_valid"]
            self._ctrl_data = ckpt["supp_acc_valid"]
        state["discarded"] = ckpt["discarded"]
        state["best_loss"] = ckpt["best_loss"]
        if "v1_best_loss" in ckpt:
            state[ScenAppStateKeys.v1_best_loss] = ckpt["v1_best_loss"]
        # Optional: reset V3 for frozen-target training (FOSSIL_RESET_V3=1). The frozen
        # u1/V1, the trajectory data and the compression set are untouched; only V3's
        # weights, optimizer moments and its best-loss baseline are re-initialised so
        # it learns a certificate from scratch against the stationary controller.
        if getattr(self.config, "RESET_V3", False) and len(self.learner) > 2:
            # The learner registers its weights as bare Parameters ("W1","b1",...), so
            # nn.Linear.reset_parameters is not reachable; re-init manually with the
            # same scheme nn.Linear uses (kaiming_uniform a=sqrt(5) weights, uniform
            # bias bounded by 1/sqrt(fan_in)).
            fan_in = None
            for name, p in self.learner[2].named_parameters():
                with torch.no_grad():
                    if name.startswith("W"):
                        torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                        fan_in = p.shape[1]
                    else:
                        bound = 1.0 / math.sqrt(fan_in) if fan_in else 0.0
                        torch.nn.init.uniform_(p, -bound, bound)
            self.optimizer[2].state.clear()
            best_nets = (best_nets[0], best_nets[1], copy.deepcopy(self.learner[2]))
            state["best_net"] = best_nets
            state["best_loss"] = np.inf
            scenapp_log.info("V3 reset for frozen-target training (fresh weights + optimizer state)")
        # Trajectory dataset: restore self.S / self.S_traj / self.init_S, then re-derive
        # the state dict's S/Sdot/S_inds/times/f/g views exactly as solve() does at entry.
        self.S = ckpt["S"]
        self.S_traj = ckpt["S_traj"]
        self.init_S = ckpt["init_S"]
        state[ScenAppStateKeys.S] = self.S["states"]
        state[ScenAppStateKeys.S_dot] = self.S["derivs"]
        state[ScenAppStateKeys.S_traj] = self.S_traj["states"]
        state[ScenAppStateKeys.S_traj_dot] = self.S_traj["derivs"]
        state[ScenAppStateKeys.S_inds] = self.S["indices"]
        state[ScenAppStateKeys.times] = self.S["times"]
        state[ScenAppStateKeys.f] = self.S["f"]
        state[ScenAppStateKeys.g] = self.S["g"]
        # RNG — so the resumed run continues the same stochastic stream.
        torch.set_rng_state(ckpt["torch_rng"])
        np.random.set_state(ckpt["np_rng"])
        return state

    def _install_signal_handlers(self):
        """Install cooperative SIGTERM/SIGINT handlers that request a checkpoint."""
        if self._ckpt_path is None:
            return
        def handler(signum, frame):
            scenapp_log.warning("Signal {} received: will checkpoint at next outer iteration".format(signum))
            self._signal_save = True
        self._prev_sig_handlers = (
            signal.signal(signal.SIGTERM, handler),
            signal.signal(signal.SIGINT, handler),
        )

    def _restore_signal_handlers(self):
        if self._prev_sig_handlers is None:
            return
        sigterm_prev, sigint_prev = self._prev_sig_handlers
        signal.signal(signal.SIGTERM, sigterm_prev)
        signal.signal(signal.SIGINT, sigint_prev)
        self._prev_sig_handlers = None

    def process_timers(self, state: dict[str, Any]) -> dict[str, Any]:
        state[ScenAppStateKeys.components_times] = [
                self.learner[0].get_timer().sum,
                self.verifier.get_timer().sum,
                ]
        print("Learner times: {}".format(self.learner[0].get_timer()))
        scenapp_log.info("Verifier times: {}".format(self.verifier.get_timer()))
        return state

    def process_certificate(
            self, S: dict[str, torch.Tensor], state: dict[str, Any], iters: int
            ) -> bool:
        stop = False
        if (
                self.config.CERTIFICATE == CertificateType.LYAPUNOV
                or self.config.CERTIFICATE == CertificateType.ROA
                ):
            self.learner.beta = self.certificate.estimate_beta(self.learner)

        #if isinstance(self.f, control.GeneralClosedLoopModel):
        #    raise NotImplementedError("Can't do controlled models")
        #    ctrl = " and controller"
        #else:
        ctrl = ""
        print(f"Found a valid {self.config.CERTIFICATE.name} certificate" + ctrl)
        stop = True
        return stop

    @property
    def result(self):
        return self._result

    def _assert_state(self):
        assert self.config.LEARNING_RATE > 0
        assert self.config.CEGIS_MAX_TIME_S > 0
        if self.config.TIME_DOMAIN == TimeDomain.DISCRETE:
            assert self.config.CERTIFICATE in (
                CertificateType.LYAPUNOV,
                CertificateType.BARRIERALT,
                )
                # Passing sets to Fossil is complicated atm and I've messed it up (passing too many can lead to bugs too).
                # This is a temporary debug check until some better way of passing sets is implemented.
            self.certificate._assert_state(self.domains, self.S)

class DoubleScenApp(SingleScenApp):
    # Not sure if this works currently

    def __init__(self, config: ScenAppConfig):
        super().__init__(config)
        self.lyap_learner, self.barr_learner = self.learner
    
    def _initialise_certificate(self):
        custom_certificate = self.config.CUSTOM_CERTIFICATE
        cert_type = certificate.get_certificate(self.config.CERTIFICATE, custom_certificate)
        if self.config.CERTIFICATE != CertificateType.RAR:
            raise ValueError("DoubleScenApp only suppots RAR certificates")
        return cert_type(self.domains, self.config)

    def _initialise_learner(self):
        learner_type = learner.get_learner(self.config.TIME_DOMAIN, self.config.CTRLAYER)

        lyap_learner = learner_type(
            self.config.N_VARS,
            self.certificate.learn,
            *self.config.N_HIDDEN_NEURONS,
            activation=self.config.ACTIVATION,
            bias=self.certificate.bias[0],
            config=self.config,
                            )
        
        barr_learner = learner_type(
            self.config.N_VARS,
            self.certificate.learn,
            *self.config.N_HIDDEN_NEURONS_ALT,
            activation=self.config.ACTIVATION_ALT,
            bias=self.certificate.bias[1],
            config=self.config,
                            )

        lyap_learner._type = CertificateType.RWS.name
        barr_learner._type = CertificateType.BARRIER.name

        return lyap_learner, barr_learner

    def _initialise_optimizer(self):
        
        optimizer = torch.optim.AdamW(
                chain(
                    *(l.parameters() for l in self.learner),
                    ),
                lr=self.config.LEARNING_RATE,
                )
        return optimizer
    
    def _initialise_verifier(self):
        lyap_num_params = sum(p.numel() for p in self.learner[0].parameters() if p.requires_grad)
        barr_num_params = sum(p.numel() for p in self.learner[1].parameters() if p.requires_grad)
        num_params = lyap_num_params + barr_num_params

        verifier_type = verifier.get_verifier_type(self.config.VERIFIER)
        verifier_instance = verifier_type(
                    self.config.N_VARS,
                    self.config.BETA,
                    self.config.N_DATA,
                    num_params,
                    self.config.VERBOSE,
                            )
        return verifier_instance

    def solve(self) -> Result:
        converge_tol = 1e-4
        Sdot = self.S["derivs"]
        S = self.S["states"]
        S_inds = self.S["indices"]
        S_traj = self.S_traj
        times = self.S["times"]
        state = self.init_state(Sdot, S, S_traj, S_inds, times)

        # Reset timers for components
        self.lyap_learner.get_timer().reset()
        
        state["net_dot"] = self.lyap_learner.nn_dot
        iters = 0
        stop = False
        N_data = self.config.N_DATA
        n_test_data = self.config.N_TEST_DATA
        old_loss = float("Inf")
        old_best = float("Inf")
        if self.config.CONVEX_NET:
            state["supps"] = {"active":0,"relaxed":0}
        else:
            state["supps"] = set()
        state["supp_len"] = self.a_priori_supps
        while not stop:
            opt_state_dict = state[ScenAppStateKeys.optimizer].state_dict()
            opt_state_dict["param_groups"][0]["lr"] = 1/(iters+1)
            state[ScenAppStateKeys.optimizer].load_state_dict(opt_state_dict)
            # Legtner component
            
            scenapp_log.debug("\033[1m Lyap Learner \033[0m")
            outputs = self.lyap_learner.get(**state)
            state = {**state, **outputs}
            
            #scenapp_log.debug("\033[1m Barr Learner \033[0m")
            #outputs = self.barr_learner.get(**state) # Alec doesn't  call barr learner for some reason?
            #state = {**state, **outputs}
            
            if self.config.CONVEX_NET:
                state["supps"] = outputs["new_supps"]
            else:
                state["supps"] = state["supps"].union(outputs["new_supps"])
            state = self.update_controller(state)

            # Translator component
            if self.config.CONVEX_NET and torch.abs(state["loss"]-old_loss) < converge_tol:
                scenapp_log.debug("\033[1m Verifier \033[0m")
                

                outputs = self.verifier.get(**state)
                state = {**state, **outputs}

                # Consolidator component # Don't think this is needed/possible for us
                #scenapp_log.debug("\033[1m Consolidator \033[0m")
                #outputs = self.consolidator.get(**state)
                #state = {**state, **outputs}
                print("Epsilon: {:.5f}".format(state[ScenAppStateKeys.bounds]))
                stop = self.process_certificate(S, state, iters)

            elif not self.config.CONVEX_NET and state["best_loss"] == 0.0:
                scenapp_log.debug("\033[1m Verifier \033[0m")
                

                outputs = self.verifier.get(**state)
                state = {**state, **outputs}

                # Consolidator component # Don't think this is needed/possible for us
                #scenapp_log.debug("\033[1m Consolidator \033[0m")
                #outputs = self.consolidator.get(**state)
                #state = {**state, **outputs}
                print("Epsilon: {:.5f}".format(state[ScenAppStateKeys.bounds]))
                stop = self.process_certificate(S, state, iters)

            elif state[ScenAppStateKeys.verification_timed_out]:
                scenapp_log.warning("Verification timed out")
                stop = True
                state[ScenAppStateKeys.bounds] = None
            elif (
                    self.config.SCENAPP_MAX_ITERS <= iters
                    ):
                scenapp_log.warning("Out of iterations")
                stop = True
                state[ScenAppStateKeys.bounds] = None
            elif not self.config.CONVEX_NET and torch.abs(state["best_loss"]-old_best) < converge_tol:
                scenapp_log.info("Convergence reached, but failed to find valid certificate, discarding samples")
                self.discard(state)
                scenapp_log.debug("Discarded {} samples so far".format(len(state["discarded"])))
                iters += 1
                old_loss = state["loss"]
                old_best = state["best_loss"]
                scenapp_log.info("Iteration: {}".format(iters))

            elif not (
                    state[ScenAppStateKeys.found]
                    or state[ScenAppStateKeys.verification_timed_out]
                    ):
                #state = self.process_cex(S, state)

                iters += 1
                old_loss = state["loss"]
                old_best = state["best_loss"]
                scenapp_log.info("Iteration: {}".format(iters))

            gc.collect()
        state = self.process_timers(state)

        #N_data = sum([S_i.shape[0] for S_i in state[ScenAppStateKeys.S].values()])
        stats = Stats(
                iters, N_data, state["components_times"], torch.initial_seed()
                )
        pre_post = perf_counter()
        a_post_eps = self.a_post_verify(state[ScenAppStateKeys.best_net], state[ScenAppStateKeys.best_net].nn_dot, n_test_data)
        post_time = perf_counter()-pre_post
        print("Direct risk calculation time: {:.5f}s".format(post_time))
        self._result = Result(state[ScenAppStateKeys.bounds], a_post_eps, state[ScenAppStateKeys.best_net], stats)
                #state[ScenAppStateKeys.net], state[ScenAppStateKeys.net_dot], n_test_data)
        return self._result




class ScenApp:
    def __new__(cls, config: ScenAppConfig) -> Union[DoubleScenApp, SingleScenApp]:
        if config.CERTIFICATE in (
                certificate.CertificateType.STABLESAFE,
                certificate.CertificateType.RAR,
                ):
            return DoubleScenApp(config)
        else:
            return SingleScenApp(config)

    
    def __init__(self, config: ScenAppConfig):
        pass

    def solve(self) -> Result:
        raise NotImplementedError("This should be implemented by child classes")
