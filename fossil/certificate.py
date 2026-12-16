"""
This module defines the Certificate class and its subclasses, which are used to guide
the learner and verifier components in the fossil library. Certificates are used to 
certify properties of a system, such as stability or safety. The module also defines 
functions for logging loss and accuracy during the learning process, and for checking 
that the domains and data are as expected for a given certificate.
"""
# Copyright (c) 2021, Alessandro Abate, Daniele Ahmed, Alec Edwards, Mirco Giacobbe, Andrea Peruffo
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Generator, Type, Any

import torch
import copy
import gc
import numpy as np
from torch.optim import Optimizer

import fossil.control as control
import fossil.logger as logger
import fossil.learner as learner
from fossil.consts import ScenAppConfig, CertificateType, DomainNames, ScenAppStateKeys
import fossil.domains as domains

XD = DomainNames.XD.value
XD1 = DomainNames.XD1.value
XD2 = DomainNames.XD2.value
XI = DomainNames.XI.value
XU = DomainNames.XU.value
XS = DomainNames.XS.value
XG = DomainNames.XG.value
XG1 = DomainNames.XG1.value
XG2 = DomainNames.XG2.value
XG_BORDER = DomainNames.XG_BORDER.value
XG1_BORDER = DomainNames.XG1_BORDER.value
XG2_BORDER = DomainNames.XG2_BORDER.value
XS_BORDER = DomainNames.XS_BORDER.value
XF = DomainNames.XF.value
XNF = DomainNames.XNF.value
XR = DomainNames.XR.value  # This is an override data set for ROA in StableSafe
HAS_BORDER = (XG, XS)
BORDERS = (XG_BORDER, XS_BORDER)
ORDER = (XD, XI, XU, XS, XG, XG_BORDER, XS_BORDER, XF, XNF)

cert_log = logger.Logger.setup_logger(__name__)


def log_loss_acc(t, loss, accuracy, verbose):
    # cert_log.debug(t, "- loss:", loss.item())
    # for k, v in accuracy.items():
    #     cert_log.debug(" - {}: {}%".format(k, v))
    loss_value = loss.item() if hasattr(loss, "item") else loss
    cert_log.debug("{} - loss: {:.5f}".format(t, loss_value))

    for k, v in accuracy.items():
        cert_log.debug(" - {}: {:.3f}%".format(k, v))


def _set_assertion(required, actual, name):
    if required != actual:
        raise ValueError(
            "Required {} {} do not match actual domains {}. Missing: {}, Not required: {}".format(
                name, required, actual, required - actual, actual - required
            )
        )


def _traj_valid_len(traj_inds):
    """Return the number of valid (non-padding) entries in a traj index tensor.

    Sind['lie'][i] is padded with traj_inds[0] after the valid entries (see
    scenapp._initialise_data). Since valid indices are strictly ascending and
    traj_inds[0] is the smallest, the first repetition of traj_inds[0] after
    position 0 marks the start of padding.
    """
    if len(traj_inds) <= 1:
        return len(traj_inds)
    repeats = (traj_inds[1:] == traj_inds[0]).nonzero()
    return repeats[0].item() + 1 if len(repeats) > 0 else len(traj_inds)


def _temporal_pairs_global(Sind, supp_samples):
    """Return (prev_inds, next_inds) global index tensors for consecutive timesteps
    within each support trajectory. Indices are into the XD-domain sample array
    (e.g. u1.squeeze(1) output). Returns (None, None) if no valid pairs exist.
    """
    prev_list = []
    next_list = []
    for i in sorted(supp_samples):
        traj_inds = Sind["lie"][i]
        vlen = _traj_valid_len(traj_inds)
        if vlen >= 2:
            prev_list.append(traj_inds[:vlen - 1])
            next_list.append(traj_inds[1:vlen])
    if not prev_list:
        return None, None
    return torch.cat(prev_list), torch.cat(next_list)


def _temporal_pairs_local(Sind, supp_samples):
    """Return (prev_local, next_local) local index tensors for consecutive timesteps
    within each support trajectory. Indices are into the supp_step_inds array
    (used in the u1 supervised burst). Returns (None, None) if no valid pairs exist.
    """
    max_len = Sind["lie"][0].shape[0]
    prev_list = []
    next_list = []
    for k, i in enumerate(sorted(supp_samples)):
        traj_inds = Sind["lie"][i]
        vlen = _traj_valid_len(traj_inds)
        if vlen >= 2:
            offset = k * max_len
            prev_list.append(torch.arange(offset, offset + vlen - 1))
            next_list.append(torch.arange(offset + 1, offset + vlen))
    if not prev_list:
        return None, None
    return torch.cat(prev_list), torch.cat(next_list)


class Certificate:
    """
    Base class for certificates, used to define new Certificates.
    Certificates are used to guide the learner and verifier components.
    Methods learn and get_constraints must be implemented by subclasses.

    Attributes:
        domains: (symbolic) domains of the system. This is a dictionary of domain names and symbolic domains as SMT
            formulae.
            These may be stored as separate attributes for each domain, or
            as a dictionary of domain names and domains. They should be accessed accordingly.
        bias: Should the network have bias terms for this certificate? (default: True)
    """

    bias = True

    def __init__(self, domains: dict[str:Any]) -> None:
        pass

    def learn(
        self,
        learner: learner.LearnerNN,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        f_torch=None,
    ) -> dict:
        """
        Learns a certificate.

        Args:
            learner: fossil learner object (inherits from torch.nn.Module )
            optimizer: torch optimiser object
            S: dict of tensors of data (keys are domain names the data corresponds to, e.g. XD, XI)
            Sdot: dict of tensors containing f(data) (keys are domain names the data corresponds to, e.g. XD, XI)
            f_torch: torch function that computes f(data) (optional, for control synthesis)

        Returns:
            dict: empty dictionary



        This function is called by the learner object. It uses the sample Pytorch data points S and Sdot to
        calculate a loss function that should be minimised so the certificate properties are satisfied. The
        learn function does not return anything, but updates the optimiser object through the optimiser.step()
        function (which in turn updates the learners weights.)

        For control synthesis, the f_torch function is passed to the certificate, which is used to recompute the
        dynamics Sdot from the data S at each loop, since the control synthesis changes with each iteration.
        """
        raise NotImplemented("Not implemented in " + self.__class__.__name__)

    def get_constraints(self, verifier, C, Cdot) -> tuple:
        """
        Returns (negation of) contraints for the certificate.
        The constraints are returned as a tuple of dictionaries, where each dictionary contains the constraints
        that should be verified together. For simplicity, as single dictionary may be returned, but it may be useful
        to verify the most difficult constraints last. If an earlier constraint is not satisfied, the later ones
        will not be checked.
        The dictionary keys are the domain names the constraints correspond to, e.g. XD, XI, XU.

        Logical operators are provided by the verifier object, e.g. _And, _Or, _Not, using the solver_fncts method,
        which returns a dictionary of functions. Eg. _And = verifier.solver_fncts()["And"].

        Example certificates assume that domains are in the form of SMT formulae, and that the certificate stores them
        as instance attributes from the __init__. User defined certificates may follow a different format, but should
        be consistent in how they are stored and accessed. They are passed to the certificate as a dictionary of
        domain names and symbolic domains as SMT formulae, this cannot be changed.

        Args:
            verifier: fossil verifier object
            C: SMT formula of Certificate
            Cdot: SMT formula of Certificate time derivative or one-step difference (for discrete systems)

        Returns:
            tuple: tuple of dictionaries of certificate conditons


        """
        raise NotImplemented("Not implemented in " + self.__class__.__name__)

    @staticmethod
    def _assert_state(domains, data):
        """Checks that the domains and data are as expected for this certificate.

        This function is an optional debugging tool, but is called within CEGIS so should not be removed or
        renamed, and should only raise an exception if the domains or data are not as expected.
        """
        pass

class Direct_control_barr(Certificate):
    """
    Certificies stability for CT and DT models
    bool LLO: last layer of ones in network
    XD: Symbolic formula of domain
    XG: Goal region (around origin)
    """

    bias = True

    def __init__(self, domains, config: ScenAppConfig) -> None:
        self.domain = domains[XD]
        self.llo = config.LLO
        self.control = config.CTRLAYER is not None
        self.D = config.DOMAINS
        self.beta = None
        self.T = config.SYSTEM[0].time_horizon
        self.config = config
        self.margin = config.MARGIN

    def compute_state_loss(self, V_U, V_I):
        relu = torch.nn.ReLU()
        
        margin = 1e-5

        unsafe_loss = -V_U #minus since V_I<0
        N_data = len(unsafe_loss)
        acc = (sum(unsafe_loss < 0))/(N_data)
        loss = relu(unsafe_loss+margin).mean()
        
        init_loss = V_I
        acc = (acc*N_data+ sum(init_loss < 0))/(2*N_data)
        loss = loss + relu(init_loss+margin).mean()
        
        return loss, {"state_acc":acc.item()*100}

    def compute_loss(
            self, 
            V,
            V_next,
            indices: list,
            req_diff: torch.tensor,
    ) -> tuple[torch.Tensor, dict]:
        """_summary_

        Args:
            V (torch.Tensor): Lyapunov samples over domain
            Vdot (torch.Tensor): Lyapunov derivative samples over domain
            circle (torch.Tensor): Circle

        Returns:
            tuple[torch.Tensor, float]: loss and accuracy
        """

        relu = torch.nn.ReLU()
         
        loss = V_next-V+req_diff
        
        stacked_inds = torch.hstack(indices["lie"])
        ind_losses = torch.reshape(loss[stacked_inds], (len(indices["lie"]),-1))
        
        ind_V = torch.reshape(V[stacked_inds], (len(indices["lie"]),-1))
       
        #inds = torch.where(ind_V<beta)
        #first_inds = [range(inds[1][torch.where(inds[0]==i)[0][0]]+1) if i in inds[0] else range(len(ind_V[0])) for i in range(len(ind_V))]
        losses = torch.max(ind_losses, axis=1)[0].squeeze()
        #losses = torch.hstack([torch.max(ind_losses[i, inds]) for i, inds in enumerate(first_inds)])
        if ind_losses.shape[0] > 1:
            acc = sum(losses <= 0)/len(losses)
        else:
            acc = (losses <= 0)
        return losses, {"traj_acc":acc.item()*100}

    def learn(
        self,
        learners: tuple,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        f_samples: list,
        g_samples: list,
        times: list,
        best_loss: float,
        best_nets: learner.LearnerNN,
        f_torch=None,
        discrete=False,
        parallel=True
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """
        torch.set_num_threads(self.config.N_THREADS)
        relu = torch.nn.ReLU()

        batch_size = len(S[XD])
        learn_loops = self.config.LEARN_LOOPS
        samples = S[XD]
        
        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]

        i3 = S[XU].shape[0]
        idot3 = len(Sdot[XU])

        samples = torch.cat([S[XD], S[XI], S[XU]])
        f_samples = f_samples[XD]
        g_samples = g_samples[XD]
        samples_dot = Sdot[XD]

        samples_with_nexts = samples[:idot1]
        states_only = torch.cat([samples[idot1:i1], samples[i1+idot2:i1+i2], samples[i1+i2+idot3:i1+i2+i3]])
        times = times[XD]
        
        states_only = torch.unsqueeze(states_only, 1)
        samples_with_nexts = torch.unsqueeze(samples_with_nexts, 1)
        samples_dot = torch.unsqueeze(samples_dot, 1)
        f_samples = torch.unsqueeze(f_samples[:idot1], 1)
        g_samples = g_samples[:idot1]
        #g_samples = torch.unsqueeze(g_samples[:idot1], 1)
        n_ctrl = g_samples.shape[1]
        supp_samples = set()
        state_sol = not all([p.requires_grad for p in learners[0].parameters()])
        best_supp_defd = False
        best_loss = 999
        best_nets = copy.deepcopy(learners)
        _control_grid = torch.arange(learners[1].u_min, learners[1].u_max, self.config.CONTROL_GRID_STEP)
        for t in range(learn_loops):
            if state_sol:
                for opt in optimizer:
                    opt.zero_grad()
                V1, Vdot, circle = learners[0].get_all(samples_with_nexts, samples_dot, times)

                V1 = torch.unsqueeze(V1, 1)
                Vdot = torch.unsqueeze(Vdot, 1)
                samples = torch.unsqueeze(samples, 2)

                V2 = learners[0](states_only)
                V2 = torch.unsqueeze(V2, 1)

                # Coordinate descent: optimize each control dim in turn (see
                # Direct_control inner loop for full comment).
                u_min = learners[1].u_min
                u_max = learners[1].u_max
                control_grid = _control_grid
                n_rounds = 2
                grid_size = control_grid.shape[0]
                chunk_size = 50
                with torch.no_grad():
                    best_u = torch.full((g_samples.shape[0], n_ctrl), (u_min + u_max) / 2,
                                        dtype=torch.float32)
                    best_u_soft = best_u.clone()
                    for _ in range(n_rounds):
                        for d in range(n_ctrl):
                            V_all = torch.empty(g_samples.shape[0], grid_size)
                            for g_start in range(0, grid_size, chunk_size):
                                g_end = min(g_start + chunk_size, grid_size)
                                chunk = control_grid[g_start:g_end]
                                u_chunk = best_u.unsqueeze(2).expand(-1, -1, chunk.shape[0]).clone()
                                u_chunk[:, d, :] = chunk.unsqueeze(0).expand(g_samples.shape[0], -1)
                                nexts_chunk = (f_samples.mT + torch.bmm(g_samples.mT, u_chunk)).mT
                                V_all[:, g_start:g_end] = learners[0](nexts_chunk.flatten(0, 1)).reshape(g_samples.shape[0], -1)
                            best_u[:, d] = control_grid[V_all.argmin(dim=1)]
                            if self.config.CONTROL_SMOOTH_TEMP > 0:
                                V_shifted = V_all - V_all.min(dim=1, keepdim=True)[0]
                                V_scale = V_shifted.max(dim=1, keepdim=True)[0] + 1e-8
                                weights = torch.softmax(-(V_shifted / V_scale) / self.config.CONTROL_SMOOTH_TEMP, dim=1)
                                best_u_soft[:, d] = (weights * control_grid.unsqueeze(0)).sum(dim=1)
                            else:
                                best_u_soft[:, d] = best_u[:, d]
                if self.config.CONTROL_GRAD_STEPS > 0:
                    u_opt = best_u.detach().clone().requires_grad_(True)
                    for _ in range(self.config.CONTROL_GRAD_STEPS):
                        nexts_opt = (f_samples.mT + torch.bmm(g_samples.mT, u_opt.unsqueeze(2))).mT
                        V_opt = learners[0](nexts_opt.squeeze(2))
                        grad_u = torch.autograd.grad(V_opt.sum(), u_opt)[0]
                        u_opt = (u_opt - self.config.CONTROL_GRAD_LR * grad_u).clamp(u_min, u_max).detach().requires_grad_(True)
                    best_u = u_opt.detach()
                    best_u_soft = best_u

                best_nexts = (f_samples.mT + torch.bmm(g_samples.mT, best_u.unsqueeze(2))).mT
                V_next = learners[0](best_nexts.squeeze(2)).unsqueeze(1)

                u1 = learners[1](samples_with_nexts)

                # Controller tracking: train u1 only on support samples.
                if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()) and len(supp_samples) > 0:
                    supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                    track_loss = ((u1.squeeze(1)[supp_step_inds] - best_u_soft[supp_step_inds]) ** 2).mean()
                    if self.config.CONTROL_EFFORT_WEIGHT > 0:
                        u_mid = (u_min + u_max) / 2
                        track_loss = track_loss + self.config.CONTROL_EFFORT_WEIGHT * ((u1.squeeze(1)[supp_step_inds] - u_mid) ** 2).mean()
                    if self.config.TEMPORAL_SMOOTH_WEIGHT > 0:
                        _prev_inds, _next_inds = _temporal_pairs_global(Sind, supp_samples)
                        if _prev_inds is not None:
                            _temporal_loss = ((u1.squeeze(1)[_next_inds] - u1.squeeze(1)[_prev_inds]) ** 2).mean()
                            track_loss = track_loss + self.config.TEMPORAL_SMOOTH_WEIGHT * _temporal_loss
                else:
                    track_loss = None

                V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                V_U = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                V_D = V2[:i1-idot1]
                
                req_diff = -((V_U.min()-V_I.max())/self.T)
                
                losses, learn_accuracy = self.compute_loss(V1, V_next, Sind, req_diff)
                
                loss, state_acc = self.compute_state_loss(V_U, V_I)
                acc = learn_accuracy|state_acc
                losses = relu(losses) + loss
                #if loss > 0:
                #    losses = relu(losses) + loss

                max_loss = torch.max(losses, 0)
                ind_max = max_loss[1].item()
                max_loss = max_loss[0]
                if len(supp_samples) == 0:
                    log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    supp_samples.add(ind_max)
                    if discrete:
                        if max_loss <= self.margin:
                            best_loss = max_loss
                            cert_log.info("No supports, max loss is zero")
                            if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()):
                                supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                                target_u = best_u_soft[supp_step_inds].detach()
                                supp_inputs = samples_with_nexts[supp_step_inds]
                                _temporal_prev, _temporal_next = _temporal_pairs_local(Sind, supp_samples)
                                for u_t in range(learn_loops - t - 1):
                                    for opt in optimizer:
                                        opt.zero_grad()
                                    u1_pred = learners[1](supp_inputs)
                                    tl = ((u1_pred.squeeze(1) - target_u) ** 2).mean()
                                    if self.config.CONTROL_EFFORT_WEIGHT > 0:
                                        u_mid = (u_min + u_max) / 2
                                        tl = tl + self.config.CONTROL_EFFORT_WEIGHT * ((u1_pred.squeeze(1) - u_mid) ** 2).mean()
                                    if self.config.TEMPORAL_SMOOTH_WEIGHT > 0 and _temporal_prev is not None:
                                        tl = tl + self.config.TEMPORAL_SMOOTH_WEIGHT * ((u1_pred.squeeze(1)[_temporal_next] - u1_pred.squeeze(1)[_temporal_prev]) ** 2).mean()
                                    tl.backward()
                                    torch.nn.utils.clip_grad_norm_(learners[1].parameters(), max_norm=1.0)
                                    optimizer[1].step()
                                    if u_t % 500 == 0:
                                        cert_log.debug("u1 track: {:.6f} at step {}".format(tl.item(), u_t))
                                    if tl.item() < 1e-4:
                                        break
                            best_nets = copy.deepcopy(learners)
                            break
                    for opt in optimizer:
                        opt.zero_grad()
                    if self.config.TRACK_WEIGHT > 0 and track_loss is not None and track_loss.requires_grad:
                        (self.config.TRACK_WEIGHT * track_loss).backward()
                    max_loss.backward()
                    if parallel:
                        for opt in optimizer:
                            opt.step()
                    else:
                        optimizer[0].step()
                else:
                    supp_loss = torch.max(losses[list(supp_samples)])
                    max_inds = (losses >= supp_loss).nonzero()
                    maximising_losses = losses[max_inds]

                    maximising_losses, max_inds = zip(*sorted(zip(maximising_losses, max_inds), reverse=True))
                    supps = list(supp_samples)
                    max_loss = torch.max(losses[supps], 0)
                    ind_max = supps[max_loss[1]]
                    max_loss = max_loss[0]
                    if max_loss < best_loss:
                        best_loss = max_loss
                        best_nets = copy.deepcopy(learners)

                    if discrete:
                        if max_loss <= self.margin:
                            true_max_loss = torch.max(losses, 0)
                            ind_true_max = true_max_loss[1].item()
                            true_max_loss = true_max_loss[0]
                            if true_max_loss <= self.margin:
                                best_loss = true_max_loss
                                cert_log.info("Zero loss, breaking loop")
                                if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()):
                                    supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                                    target_u = best_u_soft[supp_step_inds].detach()
                                    supp_inputs = samples_with_nexts[supp_step_inds]
                                    _temporal_prev, _temporal_next = _temporal_pairs_local(Sind, supp_samples)
                                    for u_t in range(learn_loops - t - 1):
                                        for opt in optimizer:
                                            opt.zero_grad()
                                        u1_pred = learners[1](supp_inputs)
                                        tl = ((u1_pred.squeeze(1) - target_u) ** 2).mean()
                                        if self.config.CONTROL_EFFORT_WEIGHT > 0:
                                            u_mid = (u_min + u_max) / 2
                                            tl = tl + self.config.CONTROL_EFFORT_WEIGHT * ((u1_pred.squeeze(1) - u_mid) ** 2).mean()
                                        if self.config.TEMPORAL_SMOOTH_WEIGHT > 0 and _temporal_prev is not None:
                                            tl = tl + self.config.TEMPORAL_SMOOTH_WEIGHT * ((u1_pred.squeeze(1)[_temporal_next] - u1_pred.squeeze(1)[_temporal_prev]) ** 2).mean()
                                        tl.backward()
                                        torch.nn.utils.clip_grad_norm_(learners[1].parameters(), max_norm=1.0)
                                        optimizer[1].step()
                                        if u_t % 500 == 0:
                                            cert_log.debug("u1 track: {:.6f} at step {}".format(tl.item(), u_t))
                                        if tl.item() < 1e-4:
                                            break
                                best_nets = copy.deepcopy(learners)
                                break
                            else:
                                cert_log.info("zero supp_loss, jumping")
                                best_loss = true_max_loss
                                supp_samples = supp_samples.union(set([ind_true_max]))
                                max_loss = true_max_loss

                    if t % 100 == 0 or t == learn_loops - 1:
                        log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    for opt in optimizer:
                        opt.zero_grad()
                    if self.config.TRACK_WEIGHT > 0 and track_loss is not None and track_loss.requires_grad:
                        (self.config.TRACK_WEIGHT * track_loss).backward()
                    supp_loss.backward()
                    if parallel:
                        for opt in optimizer:
                            opt.step()
                    else:
                        optimizer[0].step()
            else:
                state_itt = 0
                while True:
                    #for opt in optimizer:
                    optimizer[0].zero_grad()
                    V2 = learners[0](states_only)
                    V2 = torch.unsqueeze(V2, 1)
                    #R = torch.eye(Smat.shape[-1]) 

                    state_itt += 1
                    V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                    V_U = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                    V_D = V2[:i1-idot1]
                    loss,_ = self.compute_state_loss(V_U, V_I)
                    #if state_itt % 100 == 0:
                    #    import pdb; pdb.set_trace()
                    if loss <= self.margin:
                        state_sol=True
                        cert_log.info("State sol at iteration {}".format(state_itt))
                        break
                    else:
                        if state_itt % 100 == 0:
                            loss_v = loss.item() if hasattr(loss, "item") else loss
                            cert_log.debug("{} - loss: {:.10f}".format(state_itt, loss_v))

                        loss.backward()
                        optimizer[0].step()

        V1, Vdot, circle = best_nets[0].get_all(samples_with_nexts, samples_dot, times)
        u1 = best_nets[1](samples_with_nexts)

        V1 = torch.unsqueeze(V1, 1)

        V2 = best_nets[0](states_only)
        V2 = torch.unsqueeze(V2, 1)

        V_I = V2[i1-idot1:i1+i2-idot1-idot2]
        V_U = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
        V_D = V2[:i1-idot1]

        req_diff = -((V_U.min()-V_I.max())/self.T)

        # Final re-evaluation uses the coordinate-descent grid-min V-next.
        u_min = best_nets[1].u_min
        u_max = best_nets[1].u_max
        control_grid = torch.arange(u_min, u_max, self.config.CONTROL_GRID_STEP)
        n_rounds = 2
        grid_size = control_grid.shape[0]
        chunk_size = 50
        with torch.no_grad():
            best_u = torch.full((g_samples.shape[0], n_ctrl), (u_min + u_max) / 2,
                                dtype=torch.float32)
            best_u_soft = best_u.clone()
            for _ in range(n_rounds):
                for d in range(n_ctrl):
                    V_all = torch.empty(g_samples.shape[0], grid_size)
                    for g_start in range(0, grid_size, chunk_size):
                        g_end = min(g_start + chunk_size, grid_size)
                        chunk = control_grid[g_start:g_end]
                        u_chunk = best_u.unsqueeze(2).expand(-1, -1, chunk.shape[0]).clone()
                        u_chunk[:, d, :] = chunk.unsqueeze(0).expand(g_samples.shape[0], -1)
                        nexts_chunk = (f_samples.mT + torch.bmm(g_samples.mT, u_chunk)).mT
                        V_all[:, g_start:g_end] = best_nets[0](nexts_chunk.flatten(0, 1)).reshape(g_samples.shape[0], -1)
                    best_u[:, d] = control_grid[V_all.argmin(dim=1)]
                    if self.config.CONTROL_SMOOTH_TEMP > 0:
                        V_shifted = V_all - V_all.min(dim=1, keepdim=True)[0]
                        V_scale = V_shifted.max(dim=1, keepdim=True)[0] + 1e-8
                        weights = torch.softmax(-(V_shifted / V_scale) / self.config.CONTROL_SMOOTH_TEMP, dim=1)
                        best_u_soft[:, d] = (weights * control_grid.unsqueeze(0)).sum(dim=1)
                    else:
                        best_u_soft[:, d] = best_u[:, d]
        if self.config.CONTROL_GRAD_STEPS > 0:
            u_opt = best_u.detach().clone().requires_grad_(True)
            for _ in range(self.config.CONTROL_GRAD_STEPS):
                nexts_opt = (f_samples.mT + torch.bmm(g_samples.mT, u_opt.unsqueeze(2))).mT
                V_opt = best_nets[0](nexts_opt.squeeze(2))
                grad_u = torch.autograd.grad(V_opt.sum(), u_opt)[0]
                u_opt = (u_opt - self.config.CONTROL_GRAD_LR * grad_u).clamp(u_min, u_max).detach().requires_grad_(True)
            best_u = u_opt.detach()
            best_u_soft = best_u
        best_nexts = (f_samples.mT + torch.bmm(g_samples.mT, best_u.unsqueeze(2))).mT
        V_next = best_nets[0](best_nexts.squeeze(2)).unsqueeze(1)
        if self.config.TRACK_WEIGHT > 0:
            track_loss = ((u1.squeeze(1) - best_u_soft) ** 2).mean()
            if self.config.CONTROL_EFFORT_WEIGHT > 0:
                u_mid = (u_min + u_max) / 2
                track_loss = track_loss + self.config.CONTROL_EFFORT_WEIGHT * ((u1.squeeze(1) - u_mid) ** 2).mean()
            if self.config.TEMPORAL_SMOOTH_WEIGHT > 0:
                _prev_inds, _next_inds = _temporal_pairs_global(Sind, set(range(len(Sind["lie"]))))
                if _prev_inds is not None:
                    _temporal_loss = ((u1.squeeze(1)[_next_inds] - u1.squeeze(1)[_prev_inds]) ** 2).mean()
                    track_loss = track_loss + self.config.TEMPORAL_SMOOTH_WEIGHT * _temporal_loss
            cert_log.info("Track loss: {:.10f}".format(track_loss.item()))

        losses, learn_accuracy = self.compute_loss(V1, V_next, Sind, req_diff)

        loss, state_acc = self.compute_state_loss(V_U, V_I)

        losses = relu(losses) + loss
        max_loss = torch.max(losses, 0)
        ind_max = max_loss[1].item()
        max_loss = max_loss[0]

        cert_log.info("Loss is {:.10f}".format(max_loss))
        supp_samples = supp_samples.union(set([ind_max]))
        supp_samples.discard(-1)
        log_loss_acc(t, max_loss, learn_accuracy, learners[0].verbose)
        return {ScenAppStateKeys.loss: max_loss.detach(), "best_loss":best_loss, "best_net":best_nets, "new_supps": supp_samples}

    def get_violations(self, nets, S, state_data):
        violated = 0
        true_violated = 0
        
        req_diff = -(nets[0](state_data["unsafe"]).min()-nets[0](state_data["init"]).max())/self.T
        for i, (traj, traj_deriv, time, f, g) in enumerate(zip(S["states"], S["derivs"], S["times"], S["f_vals"], S["g_vals"])):
            
            traj, traj_deriv, time, f, g = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32), torch.tensor(f, dtype=torch.float32), torch.tensor(g, dtype=torch.float32)
            
            valid_inds = torch.where(self.D[XD].check_containment(traj))
            traj = traj[valid_inds]
            traj_deriv = traj_deriv[valid_inds]
            time = time[valid_inds]
            valid_inds = valid_inds[0]
            f = f[:,valid_inds]
            g = g[:,:,valid_inds]

            traj = torch.unsqueeze(traj, 1)
            traj_deriv = torch.unsqueeze(traj_deriv, 1)
            V1, Vdot, circle = nets[0].get_all(traj, traj_deriv, time) 
            u1= nets[1](traj) 
            
            V1 = torch.unsqueeze(V1, 1)
            
            Sind = {"lie":[torch.arange(len(traj))]}
            
            nexts = traj_deriv
            V_next = nets[0](nexts)
            V_next = torch.unsqueeze(V_next, 1)
        
            losses, learn_accuracy = self.compute_loss(V1, V_next, Sind, req_diff)
            
            
            unsafe_inds = torch.where(self.D[XU].check_containment(traj))
            if len(unsafe_inds[0]) > 0:
                true_violated += 1
            # We should check for value violations, but currently don't
            if losses.size() == torch.Size([]):
                if losses > 0:
                    violated += 1
            elif any(losses > 0):
                violated += 1
        return violated, true_violated
class Direct_control_RWA(Certificate):
    """
    Certificies stability for CT and DT models
    bool LLO: last layer of ones in network
    XD: Symbolic formula of domain
    XG: Goal region (around origin)
    """

    bias = True

    def __init__(self, domains, config: ScenAppConfig) -> None:
        self.domain = domains[XD]
        self.llo = config.LLO
        self.control = config.CTRLAYER is not None
        self.D = config.DOMAINS
        self.beta = None
        self.T = config.SYSTEM[0].time_horizon
        self.config = config
        self.margin = config.MARGIN

    def compute_state_loss(self, V_D, V_G, V_I, V_U, beta):
        
        relu = torch.nn.ReLU()
        
        margin = 1e-5

        state_loss = -V_D+beta
        N_data = len(state_loss)
        acc = sum(state_loss < 0)/(N_data)
        loss = relu(state_loss+margin).mean()
        
        goal_loss = V_G-(V_I.min()+V_D.min())/2#minus since V_I<0
        acc = (acc*N_data+ sum(goal_loss < 0))/(2*N_data)
        loss = loss + relu(goal_loss+margin).mean()
        
        unsafe_loss = -V_U
        acc = (acc*N_data+ sum(unsafe_loss < 0))/(2*N_data)
        loss = loss + relu(unsafe_loss+margin).mean()
        
        init_loss = V_I
        acc = (acc*N_data+ sum(init_loss < 0))/(2*N_data)
        loss = loss + relu(init_loss+margin).mean()
        
        #loss = torch.tensor([0.0]) 
        #u_max=1 # this shouldn't be hardcoced in future
        #control = relu(torch.abs(u).max(axis=1)[0])-u_max)
        #loss = loss+control.mean()
        
        return loss, {"state_acc":acc.item()*100}

    def compute_loss(
            self, 
            V,
            V_next,
            beta,
            indices: list,
            req_diff: torch.tensor,
            req_diff_2: torch.tensor,
    ) -> tuple[torch.Tensor, dict]:
        """_summary_

        Args:
            V (torch.Tensor): Lyapunov samples over domain
            Vdot (torch.Tensor): Lyapunov derivative samples over domain
            circle (torch.Tensor): Circle

        Returns:
            tuple[torch.Tensor, float]: loss and accuracy
        """

        relu = torch.nn.ReLU()
         
        loss = V_next-V+relu(req_diff)
        
        stacked_inds = torch.hstack(indices["lie"])
        ind_losses = torch.reshape(loss[stacked_inds], (len(indices["lie"]),-1))
        
        ind_V = torch.reshape(V_next[stacked_inds], (len(indices["lie"]),-1))
       
        inds = torch.where(ind_V<beta)
        first_inds = [range(inds[1][torch.where(inds[0]==i)[0][0]]+1) if i in inds[0] else range(len(ind_V[0])) for i in range(len(ind_V))]

        losses = torch.hstack([torch.max(ind_losses[i, inds]) for i, inds in enumerate(first_inds)])
        acc = sum(losses <= 0)/len(losses)

        loss = V_next-V+req_diff_2
        ind_losses_2 = torch.reshape(loss[stacked_inds], (len(indices["lie"]),-1))
        
        losses_2 = torch.max(ind_losses_2, axis=1)[0].squeeze()
        if ind_losses_2.shape[0] > 1:
            acc = sum(losses <= 0)/len(losses)
        else:
            acc = (losses <= 0)
        losses = torch.max(losses,losses_2)
        return losses, {"traj_acc":acc.item()*100}

    def learn(
        self,
        learners: tuple,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        f_samples: list,
        g_samples: list,
        times: list,
        best_loss: float,
        best_nets: learner.LearnerNN,
        f_torch=None,
        discrete=False,
        parallel=True
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """
        torch.set_num_threads(self.config.N_THREADS)
        relu = torch.nn.ReLU()

        batch_size = len(S[XD])
        learn_loops = self.config.LEARN_LOOPS
        samples = S[XD]
        
        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]

        i3 = S[XG_BORDER].shape[0]
        idot3 = len(Sdot[XG_BORDER])

        i4 = S[XG].shape[0]
        idot4 = len(Sdot[XG])

        idot5 = len(Sdot[XU])

        samples = torch.cat([S[XD], S[XI], S[XG_BORDER],  S[XG], S[XU]])
        f_samples = f_samples[XD]
        g_samples = g_samples[XD]
        samples_dot = Sdot[XD]

        samples_with_nexts = samples[:idot1]
        states_only = torch.cat([samples[idot1:i1], samples[i1+idot2:i1+i2], samples[i1+i2+idot3:i1+i2+i3], samples[i1+i2+i3+idot4:i1+i2+i3+i4], samples[i1+i2+i3+i4+idot5:]])
        times = times[XD]
        
        states_only = torch.unsqueeze(states_only, 1)
        samples_with_nexts = torch.unsqueeze(samples_with_nexts, 1)
        samples_dot = torch.unsqueeze(samples_dot, 1)
        f_samples = torch.unsqueeze(f_samples[:idot1], 1)
        #g_samples = torch.unsqueeze(g_samples[:idot1], 1)
        n_ctrl = g_samples.shape[1]
        supp_samples = set()
        state_sol = not all([p.requires_grad for p in learners[0].parameters()])
        best_supp_defd = False
        best_loss = 999
        best_nets = copy.deepcopy(learners)
        _control_grid = torch.arange(learners[1].u_min, learners[1].u_max, self.config.CONTROL_GRID_STEP)
        for t in range(learn_loops):
            if state_sol:
                for opt in optimizer:
                    opt.zero_grad()
                V1, Vdot, circle = learners[0].get_all(samples_with_nexts, samples_dot, times)

                V1 = torch.unsqueeze(V1, 1)
                Vdot = torch.unsqueeze(Vdot, 1)
                samples = torch.unsqueeze(samples, 2)

                V2 = learners[0](states_only)
                V2 = torch.unsqueeze(V2, 1)

                # Coordinate descent: optimize each control dim in turn (see
                # Direct_control inner loop for full comment).
                u_min = learners[1].u_min
                u_max = learners[1].u_max
                control_grid = _control_grid
                n_rounds = 2
                grid_size = control_grid.shape[0]
                chunk_size = 50
                with torch.no_grad():
                    best_u = torch.full((g_samples.shape[0], n_ctrl), (u_min + u_max) / 2,
                                        dtype=torch.float32)
                    best_u_soft = best_u.clone()
                    for _ in range(n_rounds):
                        for d in range(n_ctrl):
                            V_all = torch.empty(g_samples.shape[0], grid_size)
                            for g_start in range(0, grid_size, chunk_size):
                                g_end = min(g_start + chunk_size, grid_size)
                                chunk = control_grid[g_start:g_end]
                                u_chunk = best_u.unsqueeze(2).expand(-1, -1, chunk.shape[0]).clone()
                                u_chunk[:, d, :] = chunk.unsqueeze(0).expand(g_samples.shape[0], -1)
                                nexts_chunk = (f_samples.mT + torch.bmm(g_samples.mT, u_chunk)).mT
                                V_all[:, g_start:g_end] = learners[0](nexts_chunk.flatten(0, 1)).reshape(g_samples.shape[0], -1)
                            best_u[:, d] = control_grid[V_all.argmin(dim=1)]
                            if self.config.CONTROL_SMOOTH_TEMP > 0:
                                V_shifted = V_all - V_all.min(dim=1, keepdim=True)[0]
                                V_scale = V_shifted.max(dim=1, keepdim=True)[0] + 1e-8
                                weights = torch.softmax(-(V_shifted / V_scale) / self.config.CONTROL_SMOOTH_TEMP, dim=1)
                                best_u_soft[:, d] = (weights * control_grid.unsqueeze(0)).sum(dim=1)
                            else:
                                best_u_soft[:, d] = best_u[:, d]
                if self.config.CONTROL_GRAD_STEPS > 0:
                    u_opt = best_u.detach().clone().requires_grad_(True)
                    for _ in range(self.config.CONTROL_GRAD_STEPS):
                        nexts_opt = (f_samples.mT + torch.bmm(g_samples.mT, u_opt.unsqueeze(2))).mT
                        V_opt = learners[0](nexts_opt.squeeze(2))
                        grad_u = torch.autograd.grad(V_opt.sum(), u_opt)[0]
                        u_opt = (u_opt - self.config.CONTROL_GRAD_LR * grad_u).clamp(u_min, u_max).detach().requires_grad_(True)
                    best_u = u_opt.detach()
                    best_u_soft = best_u

                best_nexts = (f_samples.mT + torch.bmm(g_samples.mT, best_u.unsqueeze(2))).mT
                V_next = learners[0](best_nexts.squeeze(2)).unsqueeze(1)

                u1 = learners[1](samples_with_nexts)

                # Controller tracking: train u1 only on support samples.
                if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()) and len(supp_samples) > 0:
                    supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                    track_loss = ((u1.squeeze(1)[supp_step_inds] - best_u_soft[supp_step_inds]) ** 2).mean()
                    if self.config.CONTROL_EFFORT_WEIGHT > 0:
                        u_mid = (u_min + u_max) / 2
                        track_loss = track_loss + self.config.CONTROL_EFFORT_WEIGHT * ((u1.squeeze(1)[supp_step_inds] - u_mid) ** 2).mean()
                    if self.config.TEMPORAL_SMOOTH_WEIGHT > 0:
                        _prev_inds, _next_inds = _temporal_pairs_global(Sind, supp_samples)
                        if _prev_inds is not None:
                            _temporal_loss = ((u1.squeeze(1)[_next_inds] - u1.squeeze(1)[_prev_inds]) ** 2).mean()
                            track_loss = track_loss + self.config.TEMPORAL_SMOOTH_WEIGHT * _temporal_loss
                else:
                    track_loss = None

                V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                V_D = V2[:i1-idot1]
                V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                V_U = V2[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                beta = V_SG.min()
                
                req_diff = ((V_I.max()-beta)/self.T)
                req_diff_2 = (beta-V_U.min())/self.T
                
                losses, learn_accuracy = self.compute_loss(V1, V_next, beta, Sind, req_diff, req_diff_2)
                
                loss, state_acc = self.compute_state_loss(V_D, V_G, V_I, V_U, beta)
                acc = learn_accuracy|state_acc
                losses = relu(losses) + loss
                #if loss > 0:
                #    losses = relu(losses) + loss

                max_loss = torch.max(losses, 0)
                ind_max = max_loss[1].item()
                max_loss = max_loss[0]
                if len(supp_samples) == 0:
                    log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    supp_samples.add(ind_max)
                    if discrete:
                        if max_loss <= self.margin:
                            best_loss = max_loss
                            cert_log.info("No supports, max loss is zero")
                            if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()):
                                supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                                target_u = best_u_soft[supp_step_inds].detach()
                                supp_inputs = samples_with_nexts[supp_step_inds]
                                _temporal_prev, _temporal_next = _temporal_pairs_local(Sind, supp_samples)
                                for u_t in range(learn_loops - t - 1):
                                    for opt in optimizer:
                                        opt.zero_grad()
                                    u1_pred = learners[1](supp_inputs)
                                    tl = ((u1_pred.squeeze(1) - target_u) ** 2).mean()
                                    if self.config.CONTROL_EFFORT_WEIGHT > 0:
                                        u_mid = (u_min + u_max) / 2
                                        tl = tl + self.config.CONTROL_EFFORT_WEIGHT * ((u1_pred.squeeze(1) - u_mid) ** 2).mean()
                                    if self.config.TEMPORAL_SMOOTH_WEIGHT > 0 and _temporal_prev is not None:
                                        tl = tl + self.config.TEMPORAL_SMOOTH_WEIGHT * ((u1_pred.squeeze(1)[_temporal_next] - u1_pred.squeeze(1)[_temporal_prev]) ** 2).mean()
                                    tl.backward()
                                    torch.nn.utils.clip_grad_norm_(learners[1].parameters(), max_norm=1.0)
                                    optimizer[1].step()
                                    if u_t % 500 == 0:
                                        cert_log.debug("u1 track: {:.6f} at step {}".format(tl.item(), u_t))
                                    if tl.item() < 1e-4:
                                        break
                            best_nets = copy.deepcopy(learners)
                            break
                    for opt in optimizer:
                        opt.zero_grad()
                    if self.config.TRACK_WEIGHT > 0 and track_loss is not None and track_loss.requires_grad:
                        (self.config.TRACK_WEIGHT * track_loss).backward()
                    max_loss.backward()
                    if parallel:
                        for opt in optimizer:
                            opt.step()
                    else:
                        optimizer[0].step()
                else:
                    supp_loss = torch.max(losses[list(supp_samples)])
                    max_inds = (losses >= supp_loss).nonzero()
                    maximising_losses = losses[max_inds]

                    maximising_losses, max_inds = zip(*sorted(zip(maximising_losses, max_inds), reverse=True))
                    supps = list(supp_samples)
                    max_loss = torch.max(losses[supps], 0)
                    ind_max = supps[max_loss[1]]
                    max_loss = max_loss[0]
                    if max_loss < best_loss:
                        best_loss = max_loss
                        best_nets = copy.deepcopy(learners)

                    if discrete:
                        if max_loss <= self.margin:
                            true_max_loss = torch.max(losses, 0)
                            ind_true_max = true_max_loss[1].item()
                            true_max_loss = true_max_loss[0]
                            if true_max_loss <= self.margin:
                                best_loss = true_max_loss
                                cert_log.info("Zero loss, breaking loop")
                                if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()):
                                    supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                                    target_u = best_u_soft[supp_step_inds].detach()
                                    supp_inputs = samples_with_nexts[supp_step_inds]
                                    _temporal_prev, _temporal_next = _temporal_pairs_local(Sind, supp_samples)
                                    for u_t in range(learn_loops - t - 1):
                                        for opt in optimizer:
                                            opt.zero_grad()
                                        u1_pred = learners[1](supp_inputs)
                                        tl = ((u1_pred.squeeze(1) - target_u) ** 2).mean()
                                        if self.config.CONTROL_EFFORT_WEIGHT > 0:
                                            u_mid = (u_min + u_max) / 2
                                            tl = tl + self.config.CONTROL_EFFORT_WEIGHT * ((u1_pred.squeeze(1) - u_mid) ** 2).mean()
                                        if self.config.TEMPORAL_SMOOTH_WEIGHT > 0 and _temporal_prev is not None:
                                            tl = tl + self.config.TEMPORAL_SMOOTH_WEIGHT * ((u1_pred.squeeze(1)[_temporal_next] - u1_pred.squeeze(1)[_temporal_prev]) ** 2).mean()
                                        tl.backward()
                                        torch.nn.utils.clip_grad_norm_(learners[1].parameters(), max_norm=1.0)
                                        optimizer[1].step()
                                        if u_t % 500 == 0:
                                            cert_log.debug("u1 track: {:.6f} at step {}".format(tl.item(), u_t))
                                        if tl.item() < 1e-4:
                                            break
                                best_nets = copy.deepcopy(learners)
                                break
                            else:
                                cert_log.info("zero supp_loss, jumping")
                                best_loss = true_max_loss
                                supp_samples = supp_samples.union(set([ind_true_max]))
                                max_loss = true_max_loss

                    if t % 100 == 0 or t == learn_loops - 1:
                        log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    for opt in optimizer:
                        opt.zero_grad()
                    if self.config.TRACK_WEIGHT > 0 and track_loss is not None and track_loss.requires_grad:
                        (self.config.TRACK_WEIGHT * track_loss).backward()
                    supp_loss.backward()
                    if parallel:
                        for opt in optimizer:
                            opt.step()
                    else:
                        optimizer[0].step()
            else:
                state_itt = 0
                while True:
                    optimizer[0].zero_grad()
                    V2 = learners[0](states_only)
                    V2 = torch.unsqueeze(V2, 1)

                    state_itt += 1
                    V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                    V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                    V_D = V2[:i1-idot1]
                    V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                    V_U = V2[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                    beta = V_SG.min()
                    loss,_ = self.compute_state_loss(V_D, V_G, V_I, V_U, beta)
                    if loss <= self.margin:
                        state_sol=True
                        cert_log.info("State sol at iteration {}".format(state_itt))
                        break
                    else:
                        if state_itt % 100 == 0:
                            loss_v = loss.item() if hasattr(loss, "item") else loss
                            cert_log.debug("{} - loss: {:.10f}".format(state_itt, loss_v))

                        loss.backward()
                        optimizer[0].step()

        V1, Vdot, circle = best_nets[0].get_all(samples_with_nexts, samples_dot, times)
        u1 = best_nets[1](samples_with_nexts)

        V1 = torch.unsqueeze(V1, 1)

        V2 = best_nets[0](states_only)
        V2 = torch.unsqueeze(V2, 1)

        V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
        V_D = V2[:i1-idot1]
        V_I = V2[i1-idot1:i1+i2-idot1-idot2]
        V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
        V_U = V2[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
        beta = V_SG.min()

        req_diff = ((V_I.max()-beta)/self.T)

        # Final re-evaluation uses the coordinate-descent grid-min V-next.
        u_min = best_nets[1].u_min
        u_max = best_nets[1].u_max
        control_grid = torch.arange(u_min, u_max, self.config.CONTROL_GRID_STEP)
        n_rounds = 2
        grid_size = control_grid.shape[0]
        chunk_size = 50
        with torch.no_grad():
            best_u = torch.full((g_samples.shape[0], n_ctrl), (u_min + u_max) / 2,
                                dtype=torch.float32)
            best_u_soft = best_u.clone()
            for _ in range(n_rounds):
                for d in range(n_ctrl):
                    V_all = torch.empty(g_samples.shape[0], grid_size)
                    for g_start in range(0, grid_size, chunk_size):
                        g_end = min(g_start + chunk_size, grid_size)
                        chunk = control_grid[g_start:g_end]
                        u_chunk = best_u.unsqueeze(2).expand(-1, -1, chunk.shape[0]).clone()
                        u_chunk[:, d, :] = chunk.unsqueeze(0).expand(g_samples.shape[0], -1)
                        nexts_chunk = (f_samples.mT + torch.bmm(g_samples.mT, u_chunk)).mT
                        V_all[:, g_start:g_end] = best_nets[0](nexts_chunk.flatten(0, 1)).reshape(g_samples.shape[0], -1)
                    best_u[:, d] = control_grid[V_all.argmin(dim=1)]
                    if self.config.CONTROL_SMOOTH_TEMP > 0:
                        V_shifted = V_all - V_all.min(dim=1, keepdim=True)[0]
                        V_scale = V_shifted.max(dim=1, keepdim=True)[0] + 1e-8
                        weights = torch.softmax(-(V_shifted / V_scale) / self.config.CONTROL_SMOOTH_TEMP, dim=1)
                        best_u_soft[:, d] = (weights * control_grid.unsqueeze(0)).sum(dim=1)
                    else:
                        best_u_soft[:, d] = best_u[:, d]
        if self.config.CONTROL_GRAD_STEPS > 0:
            u_opt = best_u.detach().clone().requires_grad_(True)
            for _ in range(self.config.CONTROL_GRAD_STEPS):
                nexts_opt = (f_samples.mT + torch.bmm(g_samples.mT, u_opt.unsqueeze(2))).mT
                V_opt = best_nets[0](nexts_opt.squeeze(2))
                grad_u = torch.autograd.grad(V_opt.sum(), u_opt)[0]
                u_opt = (u_opt - self.config.CONTROL_GRAD_LR * grad_u).clamp(u_min, u_max).detach().requires_grad_(True)
            best_u = u_opt.detach()
            best_u_soft = best_u
        best_nexts = (f_samples.mT + torch.bmm(g_samples.mT, best_u.unsqueeze(2))).mT
        V_next = best_nets[0](best_nexts.squeeze(2)).unsqueeze(1)
        if self.config.TRACK_WEIGHT > 0:
            track_loss = ((u1.squeeze(1) - best_u_soft) ** 2).mean()
            if self.config.CONTROL_EFFORT_WEIGHT > 0:
                u_mid = (u_min + u_max) / 2
                track_loss = track_loss + self.config.CONTROL_EFFORT_WEIGHT * ((u1.squeeze(1) - u_mid) ** 2).mean()
            if self.config.TEMPORAL_SMOOTH_WEIGHT > 0:
                _prev_inds, _next_inds = _temporal_pairs_global(Sind, set(range(len(Sind["lie"]))))
                if _prev_inds is not None:
                    _temporal_loss = ((u1.squeeze(1)[_next_inds] - u1.squeeze(1)[_prev_inds]) ** 2).mean()
                    track_loss = track_loss + self.config.TEMPORAL_SMOOTH_WEIGHT * _temporal_loss
            cert_log.info("Track loss: {:.10f}".format(track_loss.item()))

        req_diff_2 = (beta-V_U.min())/self.T
        losses, learn_accuracy = self.compute_loss(V1, V_next, beta, Sind, req_diff, req_diff_2)

        loss,_ = self.compute_state_loss(V_D, V_G, V_I, V_U, beta)

        losses = relu(losses) + loss
        max_loss = torch.max(losses, 0)
        ind_max = max_loss[1].item()
        max_loss = max_loss[0]

        cert_log.info("Loss is {:.10f}".format(max_loss))
        supp_samples = supp_samples.union(set([ind_max]))
        supp_samples.discard(-1)
        log_loss_acc(t, max_loss, learn_accuracy, learners[0].verbose)
        return {ScenAppStateKeys.loss: max_loss.detach(), "best_loss":best_loss, "best_net":best_nets, "new_supps": supp_samples}

    def get_violations(self, nets, S, state_data):
        violated = 0
        true_violated = 0

        req_diff = (nets[0](state_data["init"]).max()-nets[0](state_data["goal_border"]).min())/self.T
        req_diff_2 = (nets[0](-state_data["unsafe"]).max()+nets[0](state_data["goal_border"]).min())/self.T
        beta = nets[0](state_data["goal_border"]).min()
        for i, (traj, traj_deriv, time, f, g) in enumerate(zip(S["states"], S["derivs"], S["times"], S["f_vals"], S["g_vals"])):
            
            traj, traj_deriv, time, f, g = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32), torch.tensor(f, dtype=torch.float32), torch.tensor(g, dtype=torch.float32)
            
            valid_inds = torch.where(self.D[XD].check_containment(traj))
            traj = traj[valid_inds]
            traj_deriv = traj_deriv[valid_inds]
            time = time[valid_inds]
            valid_inds = valid_inds[0]
            f = f[:,valid_inds]
            g = g[:,:,valid_inds]

            traj = torch.unsqueeze(traj, 1)
            traj_deriv = torch.unsqueeze(traj_deriv, 1)
            V1, Vdot, circle = nets[0].get_all(traj, traj_deriv, time) 
            u1= nets[1](traj) 
            
            V1 = torch.unsqueeze(V1, 1)
            
            Sind = {"lie":[torch.arange(len(traj))]}
            
            nexts = traj_deriv
            V_next = nets[0](nexts)
            V_next = torch.unsqueeze(V_next, 1)
        
            
            
            losses, learn_accuracy = self.compute_loss(V1, V_next, beta, Sind, req_diff, req_diff_2)
            
            if len(traj.shape) == 3:
                traj = torch.squeeze(traj,1)
            goal_inds = torch.where(self.D[XG].check_containment(traj))
            
            unsafe_inds = torch.where(self.D[XU].check_containment(traj))
            
            if len(goal_inds[0]) == 0 or len(unsafe_inds[0])>0:
                true_violated += 1
            # We should check for value violations, but currently don't
            if any(losses > 0):
                violated += 1
        return violated, true_violated
class Direct_control(Certificate):
    """
    Certificies stability for CT and DT models
    bool LLO: last layer of ones in network
    XD: Symbolic formula of domain
    XG: Goal region (around origin)
    """

    bias = True

    def __init__(self, domains, config: ScenAppConfig) -> None:
        self.domain = domains[XD]
        self.llo = config.LLO
        self.control = config.CTRLAYER is not None
        self.D = config.DOMAINS
        self.beta = None
        self.T = config.SYSTEM[0].time_horizon
        self.margin = config.MARGIN
        # V3 (frozen-controller certificate) trains/verifies with its own margin so V1 can
        # drive the controller harder (larger margin) than V3 requires, letting V3 genuinely
        # reach 0 loss (relu floor) via over-satisfaction.
        self.margin_v3 = config.V3_MARGIN if config.V3_MARGIN is not None else config.MARGIN
        # Scale on V1's required per-step decrease ONLY: >1 trains a faster
        # controller (best_u/u1 pace ~2x), while V3 certifies the unscaled
        # minimal-sufficient rate. u1 then over-satisfies V3's decrease
        # condition by a full rate unit (relu floor -> V3 loss ~0).
        self.req_diff_scale = config.REQ_DIFF_SCALE
        self.config = config

    def compute_state_loss(self, V_D, V_G, V_I, V_SD, beta, margin=None):
        relu = torch.nn.ReLU()
        
        margin = self.margin if margin is None else margin

        state_loss = -V_D+beta
        N_data = len(state_loss)
        acc = sum(state_loss < 0)/(N_data)
        loss = relu(state_loss+margin).max()
        
        goal_loss = V_G-(V_I.min()+V_D.min())/2#minus since V_I<0
        acc = (acc*N_data+ sum(goal_loss < 0))/(2*N_data)
        loss = loss + relu(goal_loss + margin).max()
        
        border_loss = -V_SD
        acc = (acc*N_data+ sum(border_loss < 0))/(2*N_data)
        loss = loss + relu(border_loss+margin).max()
        
        init_loss = V_I
        acc = (acc*N_data+ sum(init_loss < 0))/(2*N_data)
        loss = loss + relu(init_loss+margin).max()
        
        return loss, {"state_acc":acc.item()*100}

    def compute_loss(
            self, 
            V,
            V_next,
            beta,
            indices: list,
            req_diff: torch.tensor,
            margin: float = None,
    ) -> tuple[torch.Tensor, dict]:
        """_summary_

        Args:
            V (torch.Tensor): Lyapunov samples over domain
            Vdot (torch.Tensor): Lyapunov derivative samples over domain
            circle (torch.Tensor): Circle

        Returns:
            tuple[torch.Tensor, float]: loss and accuracy
        """

        relu = torch.nn.ReLU()
         
        margin = self.margin if margin is None else margin
        
        
        loss = V_next-V+relu(req_diff)+margin

        stacked_inds = torch.hstack(indices["lie"])
        ind_losses = torch.reshape(loss[stacked_inds], (len(indices["lie"]),-1))
        
        #final_reg_loss = torch.reshape(reg_loss[stacked_inds], (len(indices["lie"]),-1))[:,-1] # push final ind to origin

        ind_V = torch.reshape(V_next[stacked_inds], (len(indices["lie"]),-1))
       
        inds = torch.where(ind_V<beta)
        first_inds = [range(inds[1][torch.where(inds[0]==i)[0][0]]+1) if i in inds[0] else range(len(ind_V[0])) for i in range(len(ind_V))]

        losses = torch.hstack([torch.max(ind_losses[i, inds]) for i, inds in enumerate(first_inds)])
        #losses = losses + 10*torch.sigmoid(10*losses) * final_reg_loss

        acc = sum(losses <= margin)/len(losses)
        
        
        return losses, {"traj_acc":acc.item()*100}

    def learn(
        self,
        learners: tuple,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        f_samples: list,
        g_samples: list,
        times: list,
        best_loss: float,
        best_nets: learner.LearnerNN,
        f_torch=None,
        discrete=False,
        parallel=True
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """
        torch.set_num_threads(self.config.N_THREADS)
        relu = torch.nn.ReLU()

        batch_size = len(S[XD])
        learn_loops = self.config.LEARN_LOOPS
        samples = S[XD]
        
        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]

        i3 = S[XG_BORDER].shape[0]
        idot3 = len(Sdot[XG_BORDER])

        i4 = S[XG].shape[0]
        idot4 = len(Sdot[XG])

        idot5 = len(Sdot[XS_BORDER])

        samples = torch.cat([S[XD], S[XI], S[XG_BORDER],  S[XG], S[XS_BORDER]])
        f_samples = f_samples[XD]
        g_samples = g_samples[XD]
        samples_dot = Sdot[XD]

        samples_with_nexts = samples[:idot1]
        states_only = torch.cat([samples[idot1:i1], samples[i1+idot2:i1+i2], samples[i1+i2+idot3:i1+i2+i3], samples[i1+i2+i3+idot4:i1+i2+i3+i4], samples[i1+i2+i3+i4+idot5:]])
        times = times[XD]
        
        states_only = torch.unsqueeze(states_only, 1)
        samples_with_nexts = torch.unsqueeze(samples_with_nexts, 1)
        samples_dot = torch.unsqueeze(samples_dot, 1)
        f_samples = torch.unsqueeze(f_samples[:idot1], 1)
        #g_samples = torch.unsqueeze(g_samples[:idot1], 1)
        n_ctrl = g_samples.shape[1]
        supp_samples = set()
        # V3 trains alongside V1 throughout (the 2aff3a5 semantics under which the
        # verified-success run 4273751 was produced). The property gate in scenapp.py
        # decides when to freeze u1; V3 keeps training on the (now stationary) target.
        _certify_frozen = self.config.CERTIFY_FROZEN and len(learners) > 2
        cert_log.info("Direct control margins: V1={}, V3={}, V1 req_diff_scale={}".format(self.margin, self.margin_v3, self.req_diff_scale))
        if _certify_frozen:
            supp_samples_v3 = set()
            best_loss_v3 = 999
            best_nets_v3 = copy.deepcopy(learners[2])
            #learners[2].load_state_dict(learners[0].state_dict())
        state_sol = not all([p.requires_grad for p in learners[0].parameters()])
        #state_sol = False
        best_supp_defd = False
        border_mix = 1
        verify_only = False #True
        if verify_only:
            parallel = False
        best_loss = 999
        best_nets = copy.deepcopy(learners)
        # Precompute the control grid once (reused every inner step, not reallocated).
        _control_grid = torch.arange(learners[1].u_min, learners[1].u_max, self.config.CONTROL_GRID_STEP)
        #goal_centre = states_only[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4].mean(dim=0)
        _inner_trim_every = 100
        for t in range(learn_loops):
            # Periodic allocator trim inside the hot inner loop. Each step allocates/frees
            # large grid-chunk tensors; without this the CPU caching allocator retains
            # fragmented blocks across the 10k-step inner loop. gc.collect + empty_cache
            # (no malloc_trim: the syscall is too costly every 100 steps). torch.empty_cache
            # only exists on CUDA builds, so guard it.
            if t and t % _inner_trim_every == 0:
                gc.collect()
                if hasattr(torch, "empty_cache"):
                    torch.empty_cache()
            if state_sol:
                for opt in optimizer:
                    opt.zero_grad()
                V1, Vdot, circle = learners[0].get_all(samples_with_nexts, samples_dot, times) 
                

                V1 = torch.unsqueeze(V1, 1)
                Vdot = torch.unsqueeze(Vdot, 1)
                #u1 = torch.unsqueeze(u1, 1)
                samples = torch.unsqueeze(samples, 2)
                
                #if t % 100 ==0 :
                #    import pdb; pdb.set_trace()

                V2 = learners[0](states_only)
                
                V2 = torch.unsqueeze(V2, 1)

                # Min-controller (controlled-Lyapunov): evaluate the V decrease condition at the
                # best control from a discretised grid over [u_min, u_max]. This makes the Lyapunov
                # decrease requirement easy to satisfy (V is free to decrease at the best u), which
                # is what lets traj_acc reach 100% and the certificate verify. Model f, g are used
                # here (training only); the deployed controller remains the NN u1 (see track_loss).
                #
                # Memory: the grid forward pass is run under no_grad (no autograd intermediates,
                # ~200MB saved per step on a 1200-point grid). Only the single best-control forward
                # pass (n_traj samples, not n_traj*grid) builds an autograd graph for V's loss.
                u_min = learners[1].u_min
                u_max = learners[1].u_max
                control_grid = _control_grid
                n_rounds = 2
                grid_size = control_grid.shape[0]
                chunk_size = 50
                with torch.no_grad():
                    best_u = torch.full((g_samples.shape[0], n_ctrl), (u_min + u_max) / 2,
                                        dtype=torch.float32)
                    best_u_soft = best_u.clone()
                    for _ in range(n_rounds):
                        for d in range(n_ctrl):
                            V_all = torch.empty(g_samples.shape[0], grid_size)
                            for g_start in range(0, grid_size, chunk_size):
                                g_end = min(g_start + chunk_size, grid_size)
                                chunk = control_grid[g_start:g_end]
                                u_chunk = best_u.unsqueeze(2).expand(-1, -1, chunk.shape[0]).clone()
                                u_chunk[:, d, :] = chunk.unsqueeze(0).expand(g_samples.shape[0], -1)
                                nexts_chunk = (f_samples.mT + torch.bmm(g_samples.mT, u_chunk)).mT
                                V_all[:, g_start:g_end] = learners[0](nexts_chunk.flatten(0, 1)).reshape(g_samples.shape[0], -1)
                            best_u[:, d] = control_grid[V_all.argmin(dim=1)]
                            if self.config.CONTROL_SMOOTH_TEMP > 0:
                                V_shifted = V_all - V_all.min(dim=1, keepdim=True)[0]
                                V_scale = V_shifted.max(dim=1, keepdim=True)[0] + 1e-8
                                weights = torch.softmax(-(V_shifted / V_scale) / self.config.CONTROL_SMOOTH_TEMP, dim=1)
                                best_u_soft[:, d] = (weights * control_grid.unsqueeze(0)).sum(dim=1)
                            else:
                                best_u_soft[:, d] = best_u[:, d]
                if self.config.CONTROL_GRAD_STEPS > 0:
                    u_opt = best_u.detach().clone().requires_grad_(True)
                    for _ in range(self.config.CONTROL_GRAD_STEPS):
                        nexts_opt = (f_samples.mT + torch.bmm(g_samples.mT, u_opt.unsqueeze(2))).mT
                        V_opt = learners[0](nexts_opt.squeeze(2))
                        grad_u = torch.autograd.grad(V_opt.sum(), u_opt)[0]
                        u_opt = (u_opt - self.config.CONTROL_GRAD_LR * grad_u).clamp(u_min, u_max).detach().requires_grad_(True)
                    best_u = u_opt.detach()
                    best_u_soft = best_u

                # Single autograd forward pass on the best-control next states (n_traj, not n_traj*grid).
                best_nexts = (f_samples.mT + torch.bmm(g_samples.mT, best_u.unsqueeze(2))).mT
                V_next = learners[0](best_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)

                num_inn_steps = 100
                u1 = learners[1](samples_with_nexts)
                nexts = (f_samples.mT + torch.bmm(g_samples.mT, u1.mT)).mT

                # Controller tracking: train u1 only on support samples (the scenario-approach
                # subset). No training when supp_samples is empty (first step).
                if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()) and len(supp_samples) > 0:
                    supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                    track_loss = ((u1.squeeze(1)[supp_step_inds] - best_u_soft[supp_step_inds]) ** 2).mean()
                    if self.config.CONTROL_EFFORT_WEIGHT > 0:
                        u_mid = (u_min + u_max) / 2
                        track_loss = track_loss + self.config.CONTROL_EFFORT_WEIGHT * ((u1.squeeze(1)[supp_step_inds] - u_mid) ** 2).mean()
                    if self.config.TEMPORAL_SMOOTH_WEIGHT > 0:
                        _prev_inds, _next_inds = _temporal_pairs_global(Sind, supp_samples)
                        if _prev_inds is not None:
                            _temporal_loss = ((u1.squeeze(1)[_next_inds] - u1.squeeze(1)[_prev_inds]) ** 2).mean()
                            track_loss = track_loss + self.config.TEMPORAL_SMOOTH_WEIGHT * _temporal_loss
                else:
                    track_loss = None

                if _certify_frozen:
                    v3_nexts = (f_samples.mT + torch.bmm(g_samples.mT, u1.detach().mT)).mT
                    V3_next = learners[2](v3_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
                    V3_current = learners[2](samples_with_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
                    V3_states = learners[2](states_only)
                    V3_states = torch.unsqueeze(V3_states, 1)
                    V3_I = V3_states[i1-idot1:i1+i2-idot1-idot2]
                    V3_SG = V3_states[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                    V3_D = V3_states[:i1-idot1]
                    V3_G = V3_states[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                    V3_SD = V3_states[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                    beta_v3 = border_mix*V3_SG.min()+(1-border_mix)*V3_G.min()
                    req_diff_v3 = ((V3_I.max()-beta_v3)/self.T)
                    v3_losses, v3_acc = self.compute_loss(V3_current, V3_next, beta_v3, Sind, req_diff_v3, margin=self.margin_v3)
                    v3_state_loss, _ = self.compute_state_loss(V3_D, V3_G, V3_I, V3_SD, beta_v3, margin=self.margin_v3)
                    if v3_state_loss > 0:
                        v3_losses = relu(v3_losses) + v3_state_loss
                    else:
                        v3_losses = relu(v3_losses)

                V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                V_D = V2[:i1-idot1]
                V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                V_SD = V2[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                #beta = (V_SG.min()*9+V_G.min())/10
                beta = border_mix*V_SG.min()+(1-border_mix)*V_G.min()
                req_diff = self.req_diff_scale*((V_I.max()-beta)/self.T)
                
                # NOTE: reg_loss = torch.norm(nexts) used to be computed here every inner step
                # but was never used (only referenced in the commented line `#supp_loss = supp_loss + reg_loss`).
                losses, learn_accuracy = self.compute_loss(V1, V_next, beta, Sind, req_diff)
                loss, state_acc = self.compute_state_loss(V_D, V_G, V_I, V_SD, beta)
                acc = learn_accuracy|state_acc
                #losses = losses+loss
                #if losses.max() > 0:
                #    losses = losses + relu(loss)
                #else:
                #    losses = losses+loss

                if loss > 0:
                    losses = relu(losses) + loss
                #if loss > 0:
                #    losses = relu(losses) + loss

                max_loss = torch.max(losses, 0)
                ind_max = max_loss[1].item()
                max_loss = max_loss[0]
                if len(supp_samples) == 0:
                    log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    supp_samples.add(ind_max)
                    if discrete:
                        if max_loss <= self.margin:
                            best_loss = max_loss
                            cert_log.info("No supports, max loss is zero")
                            if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()):
                                supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                                target_u = best_u_soft[supp_step_inds].detach()
                                supp_inputs = samples_with_nexts[supp_step_inds]
                                _temporal_prev, _temporal_next = _temporal_pairs_local(Sind, supp_samples)
                                for u_t in range(learn_loops - t - 1):
                                    for opt in optimizer:
                                        opt.zero_grad()
                                    u1_pred = learners[1](supp_inputs)
                                    tl = ((u1_pred.squeeze(1) - target_u) ** 2).mean()
                                    if self.config.CONTROL_EFFORT_WEIGHT > 0:
                                        u_mid = (u_min + u_max) / 2
                                        tl = tl + self.config.CONTROL_EFFORT_WEIGHT * ((u1_pred.squeeze(1) - u_mid) ** 2).mean()
                                    if self.config.TEMPORAL_SMOOTH_WEIGHT > 0 and _temporal_prev is not None:
                                        tl = tl + self.config.TEMPORAL_SMOOTH_WEIGHT * ((u1_pred.squeeze(1)[_temporal_next] - u1_pred.squeeze(1)[_temporal_prev]) ** 2).mean()
                                    tl.backward()
                                    torch.nn.utils.clip_grad_norm_(learners[1].parameters(), max_norm=1.0)
                                    optimizer[1].step()
                                    if u_t % 500 == 0:
                                        cert_log.debug("u1 track: {:.6f} at step {}".format(tl.item(), u_t))
                                    if tl.item() < 1e-4:
                                        break
                            if _certify_frozen and best_loss_v3 > self.margin_v3:
                                u1 = learners[1](samples_with_nexts)
                                for v3_t in range(learn_loops):
                                    for opt in optimizer:
                                        opt.zero_grad()
                                    v3_nexts = (f_samples.mT + torch.bmm(g_samples.mT, u1.detach().mT)).mT
                                    V3_next = learners[2](v3_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
                                    V3_current = learners[2](samples_with_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
                                    V3_states = learners[2](states_only)
                                    V3_states = torch.unsqueeze(V3_states, 1)
                                    V3_I = V3_states[i1-idot1:i1+i2-idot1-idot2]
                                    V3_SG = V3_states[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                                    V3_D = V3_states[:i1-idot1]
                                    V3_G = V3_states[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                                    V3_SD = V3_states[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                                    beta_v3 = border_mix*V3_SG.min()+(1-border_mix)*V3_G.min()
                                    req_diff_v3 = ((V3_I.max()-beta_v3)/self.T)
                                    v3_losses, _ = self.compute_loss(V3_current, V3_next, beta_v3, Sind, req_diff_v3, margin=self.margin_v3)
                                    v3_state_loss, _ = self.compute_state_loss(V3_D, V3_G, V3_I, V3_SD, beta_v3, margin=self.margin_v3)
                                    if v3_state_loss > 0:
                                        v3_losses = relu(v3_losses) + v3_state_loss
                                    else:
                                        v3_losses = relu(v3_losses)
                                    v3_max_loss = torch.max(v3_losses, 0)
                                    v3_ind_max = v3_max_loss[1].item()
                                    v3_max_loss = v3_max_loss[0]
                                    if len(supp_samples_v3) == 0:
                                        supp_samples_v3.add(v3_ind_max)
                                        v3_active = v3_max_loss
                                    else:
                                        v3_supps = list(supp_samples_v3)
                                        v3_supp_loss = torch.max(v3_losses[v3_supps], 0)
                                        v3_ind_max = v3_supps[v3_supp_loss[1]]
                                        v3_supp_loss = v3_supp_loss[0]
                                        if v3_supp_loss < best_loss_v3:
                                            best_loss_v3 = v3_supp_loss.item()
                                            best_nets_v3 = copy.deepcopy(learners[2])
                                        if v3_supp_loss <= self.margin_v3:
                                            v3_true_max = torch.max(v3_losses, 0)
                                            v3_true_max = v3_true_max[0]
                                            if v3_true_max <= self.margin_v3:
                                                best_loss_v3 = v3_true_max.item()
                                                best_nets_v3 = copy.deepcopy(learners[2])
                                                cert_log.info("V3 converged at step {}".format(v3_t))
                                                break
                                            else:
                                                v3_true_ind = torch.max(v3_losses, 0)[1].item()
                                                supp_samples_v3 = supp_samples_v3.union(set([v3_true_ind]))
                                                v3_active = v3_true_max
                                        else:
                                            v3_active = v3_supp_loss
                                    if v3_active.item() < best_loss_v3:
                                        best_loss_v3 = v3_active.item()
                                        best_nets_v3 = copy.deepcopy(learners[2])
                                    v3_active.backward()
                                    optimizer[2].step()
                                    if v3_t % 500 == 0:
                                        cert_log.debug("v3 train: {:.6f} at step {} (best={:.6f})".format(v3_active.item(), v3_t, best_loss_v3))
                            best_nets = copy.deepcopy(learners)
                            break
                    # track_loss trains u1 (V was frozen during its forward, so no V grad);
                    # max_loss trains V (uses grid-min V-next, no u1 dep). Separate backwards.
                    for opt in optimizer:
                        opt.zero_grad()
                    if self.config.TRACK_WEIGHT > 0 and track_loss is not None and track_loss.requires_grad:
                        (self.config.TRACK_WEIGHT * track_loss).backward()
                    max_loss.backward()
                    if _certify_frozen:
                        v3_max_loss = torch.max(v3_losses, 0)
                        v3_ind_max = v3_max_loss[1].item()
                        v3_max_loss = v3_max_loss[0]
                        supp_samples_v3.add(v3_ind_max)
                        if v3_max_loss.item() < best_loss_v3:
                            best_loss_v3 = v3_max_loss.item()
                            best_nets_v3 = copy.deepcopy(learners[2])
                        v3_max_loss.backward()
                    if parallel:
                        for opt in optimizer:
                            opt.step()
                    else:
                        optimizer[0].step()
                        if _certify_frozen:
                            optimizer[2].step()
                else:
                    supp_loss = torch.max(losses[list(supp_samples)])
                    max_inds = (losses >= supp_loss).nonzero()
                    maximising_losses = losses[max_inds]
                    
                    maximising_losses, max_inds = zip(*sorted(zip(maximising_losses, max_inds), reverse=True))
                    supps = list(supp_samples)
                    max_loss = torch.max(losses[supps], 0)
                    ind_max = supps[max_loss[1]]
                    max_loss = max_loss[0]
                    if max_loss < best_loss:
                        #best_supp_defd = True
                        #best_supp_sample = set([ind_max])
                        best_loss = max_loss
                        best_nets = copy.deepcopy(learners)

                    if _certify_frozen:
                        if len(supp_samples_v3) == 0:
                            v3_max_loss = torch.max(v3_losses, 0)
                            v3_ind_max = v3_max_loss[1].item()
                            v3_max_loss = v3_max_loss[0]
                            supp_samples_v3.add(v3_ind_max)
                        else:
                            v3_supps = list(supp_samples_v3)
                            v3_supp_loss = torch.max(v3_losses[v3_supps], 0)
                            v3_ind_max = v3_supps[v3_supp_loss[1]]
                            v3_supp_loss = v3_supp_loss[0]
                            if v3_supp_loss < best_loss_v3:
                                best_loss_v3 = v3_supp_loss
                                best_nets_v3 = copy.deepcopy(learners[2])
                            if discrete and v3_supp_loss <= self.margin_v3:
                                v3_true_max = torch.max(v3_losses, 0)
                                v3_true_ind = v3_true_max[1].item()
                                v3_true_max = v3_true_max[0]
                                if v3_true_max <= self.margin_v3:
                                    best_loss_v3 = v3_true_max
                                    cert_log.info("V3 zero loss")
                                else:
                                    best_loss_v3 = v3_true_max
                                    supp_samples_v3 = supp_samples_v3.union(set([v3_true_ind]))
                                    v3_supp_loss = v3_true_max

                    if discrete:
                        if max_loss <= self.margin:
                            true_max_loss = torch.max(losses, 0)
                            ind_true_max = true_max_loss[1].item()
                            true_max_loss = true_max_loss[0]
                            if true_max_loss <=  self.margin:
                                best_loss = true_max_loss
                                cert_log.info("Zero loss, breaking loop")
                                if self.config.TRACK_WEIGHT > 0 and any(p.requires_grad for p in learners[1].parameters()):
                                    supp_step_inds = torch.cat([Sind["lie"][i] for i in sorted(supp_samples)])
                                    target_u = best_u_soft[supp_step_inds].detach()
                                    supp_inputs = samples_with_nexts[supp_step_inds]
                                    _temporal_prev, _temporal_next = _temporal_pairs_local(Sind, supp_samples)
                                    for u_t in range(learn_loops - t - 1):
                                        for opt in optimizer:
                                            opt.zero_grad()
                                        u1_pred = learners[1](supp_inputs)
                                        tl = ((u1_pred.squeeze(1) - target_u) ** 2).mean()
                                        if self.config.CONTROL_EFFORT_WEIGHT > 0:
                                            u_mid = (u_min + u_max) / 2
                                            tl = tl + self.config.CONTROL_EFFORT_WEIGHT * ((u1_pred.squeeze(1) - u_mid) ** 2).mean()
                                        if self.config.TEMPORAL_SMOOTH_WEIGHT > 0 and _temporal_prev is not None:
                                            tl = tl + self.config.TEMPORAL_SMOOTH_WEIGHT * ((u1_pred.squeeze(1)[_temporal_next] - u1_pred.squeeze(1)[_temporal_prev]) ** 2).mean()
                                        tl.backward()
                                        torch.nn.utils.clip_grad_norm_(learners[1].parameters(), max_norm=1.0)
                                        optimizer[1].step()
                                        if u_t % 500 == 0:
                                            cert_log.debug("u1 track: {:.6f} at step {}".format(tl.item(), u_t))
                                        if tl.item() < 1e-4:
                                            break
                                if _certify_frozen and best_loss_v3 > self.margin_v3:
                                    u1 = learners[1](samples_with_nexts)
                                    for v3_t in range(learn_loops):
                                        for opt in optimizer:
                                            opt.zero_grad()
                                        v3_nexts = (f_samples.mT + torch.bmm(g_samples.mT, u1.detach().mT)).mT
                                        V3_next = learners[2](v3_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
                                        V3_current = learners[2](samples_with_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
                                        V3_states = learners[2](states_only)
                                        V3_states = torch.unsqueeze(V3_states, 1)
                                        V3_I = V3_states[i1-idot1:i1+i2-idot1-idot2]
                                        V3_SG = V3_states[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                                        V3_D = V3_states[:i1-idot1]
                                        V3_G = V3_states[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                                        V3_SD = V3_states[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                                        beta_v3 = border_mix*V3_SG.min()+(1-border_mix)*V3_G.min()
                                        req_diff_v3 = ((V3_I.max()-beta_v3)/self.T)
                                        v3_losses, _ = self.compute_loss(V3_current, V3_next, beta_v3, Sind, req_diff_v3, margin=self.margin_v3)
                                        v3_state_loss, _ = self.compute_state_loss(V3_D, V3_G, V3_I, V3_SD, beta_v3, margin=self.margin_v3)
                                        if v3_state_loss > 0:
                                            v3_losses = relu(v3_losses) + v3_state_loss
                                        else:
                                            v3_losses = relu(v3_losses)
                                        v3_max_loss = torch.max(v3_losses, 0)
                                        v3_ind_max = v3_max_loss[1].item()
                                        v3_max_loss = v3_max_loss[0]
                                        if len(supp_samples_v3) == 0:
                                            supp_samples_v3.add(v3_ind_max)
                                            v3_active = v3_max_loss
                                        else:
                                            v3_supps = list(supp_samples_v3)
                                            v3_supp_loss = torch.max(v3_losses[v3_supps], 0)
                                            v3_ind_max = v3_supps[v3_supp_loss[1]]
                                            v3_supp_loss = v3_supp_loss[0]
                                            if v3_supp_loss < best_loss_v3:
                                                best_loss_v3 = v3_supp_loss.item()
                                                best_nets_v3 = copy.deepcopy(learners[2])
                                            if v3_supp_loss <= self.margin_v3:
                                                v3_true_max = torch.max(v3_losses, 0)
                                                v3_true_max = v3_true_max[0]
                                                if v3_true_max <= self.margin_v3:
                                                    best_loss_v3 = v3_true_max.item()
                                                    best_nets_v3 = copy.deepcopy(learners[2])
                                                    cert_log.info("V3 converged at step {}".format(v3_t))
                                                    break
                                                else:
                                                    v3_true_ind = torch.max(v3_losses, 0)[1].item()
                                                    supp_samples_v3 = supp_samples_v3.union(set([v3_true_ind]))
                                                    v3_active = v3_true_max
                                            else:
                                                v3_active = v3_supp_loss
                                        if v3_active.item() < best_loss_v3:
                                            best_loss_v3 = v3_active.item()
                                            best_nets_v3 = copy.deepcopy(learners[2])
                                        v3_active.backward()
                                        optimizer[2].step()
                                        if v3_t % 500 == 0:
                                            cert_log.debug("v3 train: {:.6f} at step {} (best={:.6f})".format(v3_active.item(), v3_t, best_loss_v3))
                                best_nets = copy.deepcopy(learners)
                                break
                            else:
                                cert_log.info("zero supp_loss, jumping")
                                best_loss = true_max_loss
                                supp_samples = supp_samples.union(set([ind_true_max]))
                                max_loss = true_max_loss
                    #supp_loss = supp_loss + reg_loss

                    #if (max_loss-best_loss) >= 1e-2: 
                    #    if ind_max in supp_samples:
                    #        break
                    #    else:
                    #        supp_samples = supp_samples.union(set([ind_max]))

                    if t % 100 == 0 or t == learn_loops - 1:
                        log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    # track_loss trains u1 only (V frozen during its forward);
                    # supp_loss trains V only (grid-min V-next, no u1 dep). Separate backwards.
                    for opt in optimizer:
                        opt.zero_grad()
                    if self.config.TRACK_WEIGHT > 0 and track_loss is not None and track_loss.requires_grad:
                        (self.config.TRACK_WEIGHT * track_loss).backward()
                    supp_loss.backward()
                    if _certify_frozen and len(supp_samples_v3) > 0:
                        v3_supps = list(supp_samples_v3)
                        v3_active_loss = torch.max(v3_losses[v3_supps])
                        v3_active_loss.backward()
                    if parallel:
                        for opt in optimizer:
                            opt.step()
                    else:
                        optimizer[0].step()
                        if _certify_frozen:
                            optimizer[2].step()
            else:
                state_itt = 0
                while True:
                    for opt in optimizer:
                        opt.zero_grad()
                    #optimizer[0].zero_grad()
                    V2 = learners[0](states_only)
                    V2 = torch.unsqueeze(V2, 1)
                    #R = torch.eye(Smat.shape[-1]) 

                    state_itt += 1
                    V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                    V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                    V_D = V2[:i1-idot1]
                    V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                    V_SD = V2[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                    #beta = (V_SG.min()*9+V_G.min())/10
                    beta = border_mix*V_SG.min()+(1-border_mix)*V_G.min()
                    loss,_ = self.compute_state_loss(V_D, V_G, V_I, V_SD, beta)
                    if _certify_frozen:
                        V3_s = learners[2](states_only)
                        V3_s = torch.unsqueeze(V3_s, 1)
                        V3_I = V3_s[i1-idot1:i1+i2-idot1-idot2]
                        V3_SG = V3_s[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                        V3_D = V3_s[:i1-idot1]
                        V3_G = V3_s[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                        V3_SD = V3_s[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                        beta_v3 = border_mix*V3_SG.min()+(1-border_mix)*V3_G.min()
                        v3_state_loss,_ = self.compute_state_loss(V3_D, V3_G, V3_I, V3_SD, beta_v3, margin=self.margin_v3)
                        loss = loss + v3_state_loss
                    #if state_itt % 100 == 0:
                    #    import pdb; pdb.set_trace()
                    if loss <=  self.margin:
                        state_sol=True
                        cert_log.info("State sol at iteration {}".format(state_itt))
                        break
                    else:
                        if state_itt % 100 == 0:
                            loss_v = loss.item() if hasattr(loss, "item") else loss
                            cert_log.debug("{} - loss: {:.10f}".format(state_itt, loss_v))
                            
                        loss.backward()
                        #for opt in optimizer:
                        #    opt.step()
                        optimizer[0].step()
                        if _certify_frozen:
                            optimizer[2].step()

        # NOTE: previously the lines below overwrote best_nets with copy.deepcopy(learners)
        # (the *final* inner-loop state), discarding the best net tracked via max_loss < best_loss
        # above. That made the returned best_net differ every outer iteration, which in turn made
        # the converged_controller gate in ScenApp.solve() unreachable for any non-trivial controller.
        # No longer clobber best_nets / best_loss here; the final re-evaluation below only computes
        # `loss` / `supp_samples` from the chosen best. If the old "always return final state"
        # behaviour was actually desired for some reason, revisit this.
        V1, Vdot, circle = best_nets[0].get_all(samples_with_nexts, samples_dot, times) 
        u1 = best_nets[1](samples_with_nexts) 
        
        V1 = torch.unsqueeze(V1, 1)

        V2 = best_nets[0](states_only)
        
        V2 = torch.unsqueeze(V2, 1)
        
        V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
        V_D = V2[:i1-idot1]
        V_I = V2[i1-idot1:i1+i2-idot1-idot2]
        V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
        V_SD = V2[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
        beta = border_mix*V_SG.min()+(1-border_mix)*V_G.min()
        
        req_diff = self.req_diff_scale*((V_I.max()-beta)/self.T)


        nexts = (f_samples.mT+torch.bmm(g_samples.mT,u1.mT)).mT
        # Final re-evaluation uses the coordinate-descent grid-min V-next (consistent
        # with the inner loop) so the returned max_loss is comparable to the inner-loop
        # best_loss that the ScenApp gate checks.
        u_min = best_nets[1].u_min
        u_max = best_nets[1].u_max
        control_grid = torch.arange(u_min, u_max, self.config.CONTROL_GRID_STEP)
        n_rounds = 2
        grid_size = control_grid.shape[0]
        chunk_size = 50
        with torch.no_grad():
            best_u = torch.full((g_samples.shape[0], n_ctrl), (u_min + u_max) / 2,
                                dtype=torch.float32)
            best_u_soft = best_u.clone()
            for _ in range(n_rounds):
                for d in range(n_ctrl):
                    V_all = torch.empty(g_samples.shape[0], grid_size)
                    for g_start in range(0, grid_size, chunk_size):
                        g_end = min(g_start + chunk_size, grid_size)
                        chunk = control_grid[g_start:g_end]
                        u_chunk = best_u.unsqueeze(2).expand(-1, -1, chunk.shape[0]).clone()
                        u_chunk[:, d, :] = chunk.unsqueeze(0).expand(g_samples.shape[0], -1)
                        nexts_chunk = (f_samples.mT + torch.bmm(g_samples.mT, u_chunk)).mT
                        V_all[:, g_start:g_end] = best_nets[0](nexts_chunk.flatten(0, 1)).reshape(g_samples.shape[0], -1)
                    best_u[:, d] = control_grid[V_all.argmin(dim=1)]
                    if self.config.CONTROL_SMOOTH_TEMP > 0:
                        V_shifted = V_all - V_all.min(dim=1, keepdim=True)[0]
                        V_scale = V_shifted.max(dim=1, keepdim=True)[0] + 1e-8
                        weights = torch.softmax(-(V_shifted / V_scale) / self.config.CONTROL_SMOOTH_TEMP, dim=1)
                        best_u_soft[:, d] = (weights * control_grid.unsqueeze(0)).sum(dim=1)
                    else:
                        best_u_soft[:, d] = best_u[:, d]
        if self.config.CONTROL_GRAD_STEPS > 0:
            u_opt = best_u.detach().clone().requires_grad_(True)
            for _ in range(self.config.CONTROL_GRAD_STEPS):
                nexts_opt = (f_samples.mT + torch.bmm(g_samples.mT, u_opt.unsqueeze(2))).mT
                V_opt = best_nets[0](nexts_opt.squeeze(2))
                grad_u = torch.autograd.grad(V_opt.sum(), u_opt)[0]
                u_opt = (u_opt - self.config.CONTROL_GRAD_LR * grad_u).clamp(u_min, u_max).detach().requires_grad_(True)
            best_u = u_opt.detach()
            best_u_soft = best_u
        best_nexts = (f_samples.mT + torch.bmm(g_samples.mT, best_u.unsqueeze(2))).mT
        V_next = best_nets[0](best_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
        if self.config.TRACK_WEIGHT > 0:
            track_loss = ((u1.squeeze(1) - best_u_soft) ** 2).mean()
            if self.config.CONTROL_EFFORT_WEIGHT > 0:
                u_mid = (u_min + u_max) / 2
                track_loss = track_loss + self.config.CONTROL_EFFORT_WEIGHT * ((u1.squeeze(1) - u_mid) ** 2).mean()
            if self.config.TEMPORAL_SMOOTH_WEIGHT > 0:
                _prev_inds, _next_inds = _temporal_pairs_global(Sind, set(range(len(Sind["lie"]))))
                if _prev_inds is not None:
                    _temporal_loss = ((u1.squeeze(1)[_next_inds] - u1.squeeze(1)[_prev_inds]) ** 2).mean()
                    track_loss = track_loss + self.config.TEMPORAL_SMOOTH_WEIGHT * _temporal_loss
            cert_log.info("Track loss: {:.10f}".format(track_loss.item()))

        losses, learn_accuracy = self.compute_loss(V1, V_next, beta,Sind, req_diff)

        loss,_ = self.compute_state_loss(V_D, V_G, V_I, V_SD, beta)
        
        losses = relu(losses) + loss
        max_loss = torch.max(losses, 0)
        ind_max = max_loss[1].item()
        max_loss = max_loss[0]
        
        #if max_loss <= best_loss:
        # best_loss is the tracked minimum from the inner loop; don't overwrite it with the
        # final re-evaluation max_loss (that would break the converged_controller gate). The
        # current `max_loss` here is reported separately via the log line below.
        cert_log.info("Loss is {:.10f}".format(max_loss))
        supp_samples = supp_samples.union(set([ind_max]))
        if best_supp_defd:
            supp_samples = supp_samples.union(best_supp_sample)
        
        supp_samples.discard(-1)
        log_loss_acc(t, max_loss, learn_accuracy, learners[0].verbose)
        if _certify_frozen:
            all_supps = supp_samples.union(supp_samples_v3)
            all_supps.discard(-1)
            return {ScenAppStateKeys.loss: max_loss.detach(), "best_loss":best_loss_v3, ScenAppStateKeys.v1_best_loss: best_loss, "best_net":(best_nets[0], best_nets[1], best_nets_v3), "new_supps": all_supps}
        return {ScenAppStateKeys.loss: max_loss.detach(), "best_loss":best_loss, ScenAppStateKeys.v1_best_loss: best_loss, "best_net":best_nets, "new_supps": supp_samples}
    def get_violations(self, nets, S, state_data):
        violated = 0
        true_violated = 0
        
        cert_net = nets[2] if (self.config.CERTIFY_FROZEN and len(nets) > 2) else nets[0]
        # V3's loss bakes in V3's margin; the violation count must use the same margin.
        cert_margin = self.margin_v3 if (self.config.CERTIFY_FROZEN and len(nets) > 2) else self.margin
        req_diff = (cert_net(state_data["init"]).max()-cert_net(state_data["goal_border"]).min())/self.T
        beta = cert_net(state_data["goal_border"]).min()
        for i, (traj, traj_deriv, time, f, g) in enumerate(zip(S["states"], S["derivs"], S["times"], S["f_vals"], S["g_vals"])):
            
            traj, traj_deriv, time, f, g = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32), torch.tensor(f, dtype=torch.float32), torch.tensor(g, dtype=torch.float32)
            
            valid_inds = torch.where(self.D[XD].check_containment(traj))
            traj = traj[valid_inds]
            traj_deriv = traj_deriv[valid_inds]
            time = time[valid_inds]
            valid_inds = valid_inds[0]
            f = f[:,valid_inds]
            g = g[:,:,valid_inds]

            traj = torch.unsqueeze(traj, 1)
            traj_deriv = torch.unsqueeze(traj_deriv, 1)
            V1, Vdot, circle = cert_net.get_all(traj, traj_deriv, time) 
            u1= nets[1](traj) 
            
            V1 = torch.unsqueeze(V1, 1)
            
            Sind = {"lie":[torch.arange(len(traj))]}
            
            nexts = traj_deriv
            V_next = cert_net(nexts)
            V_next = torch.unsqueeze(V_next, 1)
            
            #nexts_spaced = (f.mT+torch.bmm(g.mT, torch.arange(nets[1].u_min,nets[1].u_max,0.01).unsqueeze(0).repeat(g.shape[0],1,1))).mT
            #V_next_min_space = nets[0](nexts_spaced.flatten(0,1)).reshape(g.shape[0],-1).min(axis=1)[0]
            #V_next_min_space = V_next_min_space.unsqueeze(1)
            #V_next_min_space = V_next_min_space.unsqueeze(1)
            #V_next = V_next_min_space
        
            
            
            
            losses, learn_accuracy = self.compute_loss(V1, V_next, beta, Sind, req_diff, margin=cert_margin)
            
            if len(traj.shape) == 3:
                traj = torch.squeeze(traj,1)
            goal_inds = torch.where(self.D[XG].check_containment(traj))
            if len(goal_inds[0]) == 0:
                true_violated += 1
            # We should check for value violations, but currently don't
            if any(losses >= cert_margin):
                violated += 1
        return violated, true_violated

class Direct_control_PD(Direct_control):
    """Single-certificate direct synthesis for a state-dependent PD feedback controller.

    learners = (V, pi) where pi is learner.PDController:
        u(x) = clip(-(softplus(a(x))*x[0] + softplus(b(x))*x[1]), u_min, u_max)
    V is trained on pi's differentiable successors (joint gradients to both nets);
    no grid-min proxy and no tracking loss. Deployment uses pi(x) alone (dynamics-free).

    Guards against the self-referential req_diff degeneracy: PD_GAP_ANCHOR G > 0 pins
        V_I.max >= 0, beta <= -G, V_G.max <= -1.5G
    so the demanded rate has a real magnitude and cannot collapse towards 0.

    Scenario bookkeeping (support set / best tracking) mirrors Direct_control's main
    loop; ScenApp's property freeze gate, verification, epsilon and a-posteriori are
    reused unchanged (get_violations inherits with cert_net = nets[0] for 2 nets).
    """

    def learn(
        self,
        learners: tuple,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        f_samples: list,
        g_samples: list,
        times: list,
        best_loss: float,
        best_nets: learner.LearnerNN,
        f_torch=None,
        discrete=False,
        parallel=True
    ) -> dict:
        torch.set_num_threads(self.config.N_THREADS)
        relu = torch.nn.ReLU()
        learn_loops = self.config.LEARN_LOOPS

        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]
        i3 = S[XG_BORDER].shape[0]
        idot3 = len(Sdot[XG_BORDER])
        i4 = S[XG].shape[0]
        idot4 = len(Sdot[XG])
        idot5 = len(Sdot[XS_BORDER])

        samples = torch.cat([S[XD], S[XI], S[XG_BORDER], S[XG], S[XS_BORDER]])
        f_samples = f_samples[XD]
        g_samples = g_samples[XD]
        samples_with_nexts = samples[:idot1]
        states_only = torch.cat([
            samples[idot1:i1],
            samples[i1+idot2:i1+i2],
            samples[i1+i2+idot3:i1+i2+i3],
            samples[i1+i2+i3+idot4:i1+i2+i3+i4],
            samples[i1+i2+i3+i4+idot5:],
        ])
        times = times[XD]

        states_only = torch.unsqueeze(states_only, 1)
        samples_with_nexts = torch.unsqueeze(samples_with_nexts, 1)
        f_samples = torch.unsqueeze(f_samples[:idot1], 1)
        n_ctrl = g_samples.shape[1]

        border_mix = 1
        margin = self.margin
        G = float(getattr(self.config, "PD_GAP_ANCHOR", 0.0) or 0.0)

        supp_samples = set()
        best_loss_l = float(best_loss.item()) if torch.is_tensor(best_loss) else float(best_loss)
        best_nets_l = best_nets
        max_loss_t = torch.tensor(0.0)
        cert_log.info("Direct control PD: margin={}, anchor_gap={}".format(margin, G))

        for t in range(learn_loops):
            for opt in optimizer:
                opt.zero_grad()

            V_states = learners[0](states_only)
            V_states = torch.unsqueeze(V_states, 1)
            V_I = V_states[i1-idot1:i1+i2-idot1-idot2]
            V_SG = V_states[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
            V_D = V_states[:i1-idot1]
            V_G = V_states[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
            V_SD = V_states[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
            beta = border_mix*V_SG.min()+(1-border_mix)*V_G.min()
            req_diff = ((V_I.max()-beta)/self.T)

            # pi's differentiable one-step successors. Dynamics are used for TRAINING
            # only; the deployed controller is the state-feedback law pi(x).
            u = learners[1](samples_with_nexts)
            nexts = (f_samples.mT + torch.bmm(g_samples.mT, u.mT)).mT
            V_next = learners[0](nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)
            V_cur = learners[0](samples_with_nexts.squeeze(2)).unsqueeze(1).unsqueeze(1)

            losses, _ = self.compute_loss(V_cur, V_next, beta, Sind, req_diff)
            state_loss, _ = self.compute_state_loss(V_D, V_G, V_I, V_SD, beta)
            if G > 0:
                # Anchors must vanish exactly at their target (floor 0), else they add a
                # permanent >= margin floor that makes the certificate infeasible and the
                # update gate unreachable. The gap anchor subsumes beta <= -G because the
                # existing init condition already pins V_I.max <= 0.
                state_loss = (state_loss
                              + relu(G - (V_I.max() - beta))   # gap = V_I.max - beta >= G
                              + relu(V_G.max() + 1.5*G))       # goal values <= -1.5 G
            if state_loss > 0:
                losses = relu(losses) + state_loss
            else:
                losses = relu(losses)

            max_loss = torch.max(losses, 0)
            ind_max = max_loss[1].item()
            max_loss_t = max_loss[0]

            if len(supp_samples) == 0:
                supp_samples.add(ind_max)
                if discrete and max_loss_t <= margin:
                    best_loss_l = max_loss_t.item()
                    best_nets_l = copy.deepcopy(learners)
                    cert_log.info("No supports, max loss is zero")
                    break
                if max_loss_t.item() < best_loss_l:
                    best_loss_l = max_loss_t.item()
                    best_nets_l = copy.deepcopy(learners)
                max_loss_t.backward()
                for opt in optimizer:
                    opt.step()
                continue

            supps = list(supp_samples)
            supp_loss = torch.max(losses[supps], 0)
            supp_val = supp_loss[0]
            if discrete and supp_val <= margin:
                true_max = torch.max(losses, 0)
                if true_max[0] <= margin:
                    best_loss_l = true_max[0].item()
                    best_nets_l = copy.deepcopy(learners)
                    cert_log.info("Certificate converged at step {}".format(t))
                    break
                supp_samples.add(true_max[1].item())
                supp_val = true_max[0]
            if supp_val.item() < best_loss_l:
                best_loss_l = supp_val.item()
                best_nets_l = copy.deepcopy(learners)
            supp_val.backward()
            for opt in optimizer:
                opt.step()

        return {ScenAppStateKeys.loss: max_loss_t.detach(),
                "best_loss": best_loss_l,
                ScenAppStateKeys.v1_best_loss: best_loss_l,
                "best_net": best_nets_l,
                "new_supps": supp_samples}

class Dissipativity(Certificate):
    """
    Certificies stability for CT and DT models
    bool LLO: last layer of ones in network
    XD: Symbolic formula of domain
    XG: Goal region (around origin)
    """

    bias = True

    def __init__(self, domains, config: ScenAppConfig) -> None:
        self.domain = domains[XD]
        self.llo = config.LLO
        self.control = config.CTRLAYER is not None
        self.D = config.DOMAINS
        self.beta = None
        self.T = config.SYSTEM.time_horizon
        self.config = config

    def compute_state_loss(self, Q, S, R, V_D, V_G, V_I, beta):
        relu = torch.nn.ReLU()
        

        eigs = torch.linalg.eigvalsh(-R)[:,-1]+1e-5
        loss = relu(eigs).mean()
        
        N_data = len(eigs)
        acc = torch.tensor([0.0])
        
        if loss == 0:
            state_loss = -V_D+beta
            #acc = sum(state_loss <= 0)/(N_data)
            #loss = loss + relu(state_loss).mean()
            goal_loss = V_G-(V_I.min()+V_D.min())/2#minus since V_I<0
            #acc = (acc*N_data+ sum(goal_loss <= 0))/(2*N_data)
            #loss = loss + relu(goal_loss).mean()
            first = torch.bmm(S,torch.inverse(R))
            second = torch.bmm(first, S.mT)
            losses = second-Q
            relud_losses = relu(-losses.squeeze())
            acc = sum(relud_losses <= 0)/(N_data)
            #acc = (acc*N_data+ sum(relud_losses <= 0))/(2*N_data)
            loss = loss+relud_losses.mean()
            u_max=1 # this shouldn't be hardcoced in future
            control = relu(torch.abs(torch.bmm(S,torch.inverse(R)).max(axis=1)[0])-u_max)
            loss = loss+control.mean()
            acc = (acc*N_data+ sum(control<=0))/(2*N_data)
        else:
            loss = loss + 1
        return loss, {"state_acc":acc.item()*100}

    def compute_loss(
            self, 
            V,
            Vdot,
            V_next,
            Q,
            S,
            f,
            g,
            samples,
            traj_nexts,
            nexts,
            L,
            L_next,
            R,
            indices: list,
            xnext_term
    ) -> tuple[torch.Tensor, dict]:
        """_summary_

        Args:
            V (torch.Tensor): Lyapunov samples over domain
            Vdot (torch.Tensor): Lyapunov derivative samples over domain
            circle (torch.Tensor): Circle

        Returns:
            tuple[torch.Tensor, float]: loss and accuracy
        """

        #import pdb; pdb.set_trace()        
        relu = torch.nn.ReLU()
         
        big_nexts = torch.vstack([torch.vstack((n,t_next)) for (n, t_next) in zip(nexts, traj_nexts)])
        L = torch.vstack([torch.vstack((L_n,L_i)) for L_n, L_i in zip(L_next, L)])
        Vdot = torch.vstack([torch.vstack((V_n-V_elem,Vdot_elem)) for V_n, V_elem, Vdot_elem in zip(V_next, V,Vdot)])

        num_repeats = nexts.shape[1]+1
        #L = L.repeat((num_repeats, 1, 1))
        f = f.repeat((num_repeats, 1, 1))
        g = g.repeat((num_repeats, 1, 1))
        Q = Q.repeat((num_repeats, 1, 1))
        V = V.repeat((num_repeats, 1, 1))
        S = S.repeat((num_repeats, 1, 1))
        R = R.repeat((num_repeats, 1, 1))
        #Vdot = Vdot.repeat((num_repeats, 1, 1))
        L = L.unsqueeze(2).mT
        big_nexts = big_nexts.unsqueeze(2).mT
        Vdot = Vdot.unsqueeze(2)


        #UL_traj = (torch.bmm(traj_nexts,L.mT)-torch.bmm(f,L.mT))-Vdot+Q
        #UL_random = xnext_term-torch.bmm(f,L.mT)+Q+V
        #UL = torch.min(UL_traj, UL_random) 
        
        UL = (torch.bmm(big_nexts,L.mT)-torch.bmm(f,L.mT))-Vdot+Q
        
        #
        #loss = V_next-V+torch.bmm(torch.bmm(S, torch.inverse(R)), S.mT)-Q+0*relu(L_next[0,0,0])
        #loss = V_next-V+0*relu(L_next[0,0,0])
        
        # change this if success
        #UL = (torch.bmm(nexts,L_next.mT)-torch.bmm(f,L_next.mT))-V_next+V+Q
        #UR = S.mT-0.5*torch.bmm(g,L_next.mT)
        UR = S.mT-0.5*torch.bmm(g,L.mT)
        U = torch.cat((UL, UR), 2)
        BR = R

        B = torch.cat((UR, BR),2)

        mat = torch.cat((U,B),1)
        eigs = torch.linalg.eigvalsh(-mat)[:,-1]
        
        eigs = eigs.reshape((num_repeats, -1))
        eigs = eigs.max(axis=0)[0]
        eigs = torch.hstack((eigs, torch.tensor([0])))
        
        stacked_inds = torch.hstack(indices["lie"])
        #import pdb; pdb.set_trace()
        #stacked_inds = stacked_inds.unsqueeze(1).repeat((1,11)).flatten()
        ind_eigs = torch.reshape(eigs[stacked_inds], (len(indices["lie"]),-1))
        losses = torch.max(ind_eigs,dim=1)[0]
        #stacked_inds = torch.hstack(indices["lie"])
        ##stacked_inds = stacked_inds.unsqueeze(1).repeat((1,11)).flatten()
        #ind_losses = torch.reshape(loss[stacked_inds], (len(indices["lie"]),-1))
        #losses = torch.max(ind_losses,dim=1)[0]
        acc = sum(losses <= 0)/len(losses)
        #max_eig = torch.max(eigs)
        return losses, {"traj_acc":acc.item()*100}

    def learn(
        self,
        learners: tuple,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        f_samples: list,
        g_samples: list,
        times: list,
        best_loss: float,
        best_nets: learner.LearnerNN,
        f_torch=None,
        discrete=False,
        parallel=True
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """
        torch.set_num_threads(self.config.N_THREADS)
        relu = torch.nn.ReLU()

        batch_size = len(S[XD])
        learn_loops = self.config.LEARN_LOOPS
        samples = S[XD]
        
        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]

        i3 = S[XG_BORDER].shape[0]
        idot3 = len(Sdot[XG_BORDER])

        i4 = S[XG].shape[0]
        idot4 = len(Sdot[XG])

        idot5 = len(Sdot[XS_BORDER])

        samples = torch.cat([S[XD], S[XI], S[XG_BORDER],  S[XG]])
        f_samples = f_samples[XD]
        g_samples = g_samples[XD]
        samples_dot = Sdot[XD]

        samples_with_nexts = samples[:idot1]
        states_only = torch.cat([samples[idot1:i1], samples[i1+idot2:i1+i2], samples[i1+i2+idot3:i1+i2+i3], samples[i1+i2+i3+idot4:i1+i2+i3+i4]])
        times = times[XD]
        
        states_only = torch.unsqueeze(states_only, 1)
        samples_with_nexts = torch.unsqueeze(samples_with_nexts, 1)
        samples_dot = torch.unsqueeze(samples_dot, 1)
        f_samples = torch.unsqueeze(f_samples[:idot1], 1)
        g_samples = torch.unsqueeze(g_samples[:idot1], 1)
        supp_samples = set()
        state_sol = False
        best_supp_defd = False
        for t in range(learn_loops):
            if state_sol:
                for opt in optimizer:
                    opt.zero_grad()
                V1, Vdot, circle = learners[0].get_all(samples_with_nexts, samples_dot, times) 
                Q1 = learners[1](samples_with_nexts) 
                S1 = learners[2](samples_with_nexts) 
                R1 = learners[3](samples_with_nexts)
                #L1 = learners[4](samples_with_nexts)
                L1 = learners[4](samples_dot)
                #L1 = learners[4](torch.ones_like(samples_with_nexts))
                

                V1 = torch.unsqueeze(V1, 1)
                Vdot = torch.unsqueeze(Vdot, 1)
                Q1 = torch.unsqueeze(Q1, 1)
                #S1 = torch.unsqueeze(S1, 1)
                L = L1
                #L = torch.unsqueeze(L1, 1)
                samples = torch.unsqueeze(samples, 2)
                
                
    
                V2 = learners[0](states_only)
                Q2 = learners[1](states_only)[:i1-idot1]
                S2 = learners[2](states_only)[:i1-idot1]
                R2 = learners[3](states_only)[:i1-idot1]
                
                V2 = torch.unsqueeze(V2, 1)
                Q2 = torch.unsqueeze(Q2, 1)
                #S2 = torch.unsqueeze(S2, 1)
                #nexts = torch.vstack((samples_dot,states_only[:i1-idot1])) #this depends on samples, which we don't want
                #nexts = (f_samples.mT+torch.bmm(g_samples.mT,-torch.bmm(S1,torch.inverse(R1)))).mT 
                u_samples = torch.arange(-1, 1.01, 0.02)
                nexts = (f_samples.mT+torch.bmm(g_samples.mT,u_samples.unsqueeze(1).repeat(10,1,1).mT)).mT 
                #nexts = states_only[:i1-idot1] 
                V_next = torch.vstack([learners[0](n) for n in nexts]) 
                #V_next = torch.learners[0](nexts)
                V_next = torch.unsqueeze(V_next, 2)
                #L_next = learners[4](torch.ones_like(nexts))
                #L_next = learners[4](torch.ones_like(nexts))

                #xnext_term = torch.min(torch.bmm(L_next.mT, nexts)-V_next)
                xnext_term = 0
                L_next = learners[4](nexts)

                #import pdb; pdb.set_trace()

                V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                V_D = V2[:i1-idot1]
                V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                beta = V_SG.min()
                
                nexts_ind = (t*10)%(i1-idot1)
                #losses, learn_accuracy = self.compute_loss(V1, Vdot, V_next[nexts_ind:nexts_ind+10], Q1, S1, f_samples, g_samples, samples_with_nexts, samples_dot, nexts[nexts_ind:nexts_ind+10], L, L_next[nexts_ind:nexts_ind+10], R1, Sind, xnext_term)
                losses, learn_accuracy = self.compute_loss(V1, Vdot, V_next, Q1, S1, f_samples, g_samples, samples_with_nexts, samples_dot, nexts, L, L_next, R1, Sind, xnext_term)
                
                loss, state_acc = self.compute_state_loss(Q2, S2, R2, V_D, V_G, V_I, beta)
                acc = learn_accuracy|state_acc
                losses = relu(losses) + loss
                #if loss > 0:
                #    losses = relu(losses) + loss

                max_loss = torch.max(losses, 0)
                ind_max = max_loss[1].item()
                max_loss = max_loss[0]
                if len(supp_samples) == 0:
                    log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    supp_samples.add(ind_max)
                    if discrete:
                        if max_loss <= 0:
                            best_nets = copy.deepcopy(learners)
                            print("No supports, max loss is zero")
                            break
                    max_loss.backward()
                    for opt in optimizer:
                        opt.step()
                else:
                    supp_loss = torch.max(losses[list(supp_samples)])
                    max_inds = (losses >= supp_loss).nonzero()
                    maximising_losses = losses[max_inds]
                    
                    maximising_losses, max_inds = zip(*sorted(zip(maximising_losses, max_inds), reverse=True))
                    supps = list(supp_samples)
                    max_loss = torch.max(losses[supps], 0)
                    ind_max = supps[max_loss[1]]
                    max_loss = max_loss[0]
                    if max_loss < best_loss:
                        #best_supp_defd = True
                        #best_supp_sample = set([ind_max])
                        best_loss = max_loss
                        best_nets = copy.deepcopy(learners)
    
                    if discrete:
                        if max_loss <= 0:
                            true_max_loss = torch.max(losses, 0)
                            ind_true_max = true_max_loss[1].item()
                            true_max_loss = true_max_loss[0]
                            if true_max_loss <= 0:
                                best_loss = true_max_loss
                                best_nets = copy.deepcopy(learners)
                                print("Zero loss, breaking loop")
                                break
                            else:
                                print("zero supp_loss, jumping")
                                best_loss = true_max_loss
                                supp_samples = supp_samples.union(set([ind_true_max]))
                                max_loss = true_max_loss

                    #if (max_loss-best_loss) >= 1e-2: 
                    #    if ind_max in supp_samples:
                    #        break
                    #    else:
                    #        supp_samples = supp_samples.union(set([ind_max]))

                    if t % 100 == 0 or t == learn_loops - 1:
                        log_loss_acc(t, max_loss, acc, learners[0].verbose)
                    for opt in optimizer:
                        opt.zero_grad()
                    supp_loss.backward(retain_graph=True)
                    supp_grads = torch.hstack([
                        torch.hstack([torch.flatten(param.grad) for param in l.parameters()])
                        for l in learners])
                    new_supp = False
                    if supp_loss != max_loss:
                        #if supp_loss == 0:
                        #    print("zero supp_loss, jumping")
                        #    supp_samples = supp_samples.union(set([ind_max]))
                        #    max_loss.backward()
                        #    new_supp=True
                        for ind, loss in zip(max_inds, maximising_losses):
                            for opt in optimizer:
                                opt.zero_grad()
                            loss.backward(retain_graph=True)
                            grads = torch.hstack([
                                torch.hstack([torch.flatten(param.grad) for param in l.parameters()])
                                for l in learners])
                            inner = torch.inner(grads, supp_grads)
                            #if torch.abs(supp_loss-prev_supp_loss) < 1e-10: #convergence of support loss check
                            if inner <= 0:
                                supp_samples = supp_samples.union(set([ind.item()]))
                                new_supp = True
                                break
                    if not new_supp:
                        for opt in optimizer:
                            opt.zero_grad()
                        supp_loss.backward()
                    for opt in optimizer:
                        opt.step()
            else:
                state_itt = 0
                while True:
                    for opt in optimizer:
                        opt.zero_grad()
                    Q = learners[1](states_only)
                    Smat = learners[2](states_only)
                    Q = torch.unsqueeze(Q, 1)
                    #Smat = torch.unsqueeze(Smat, 1)
                    R = learners[3](states_only)
                    V2 = learners[0](states_only)
                    V2 = torch.unsqueeze(V2, 1)
                    #R = torch.eye(Smat.shape[-1]) 

                    state_itt += 1
                    V_I = V2[i1-idot1:i1+i2-idot1-idot2]
                    V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                    V_D = V2[:i1-idot1]
                    V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                    beta = V_SG.min()
                    loss,_ = self.compute_state_loss(Q, Smat, R, V_D, V_G, V_I, beta)
                    #if state_itt % 100 == 0:
                    #    import pdb; pdb.set_trace()
                    if loss == 0:
                        state_sol=True
                        print("State sol at iteration {}".format(state_itt))
                        break
                    else:
                        if state_itt % 100 == 0:
                            loss_v = loss.item() if hasattr(loss, "item") else loss
                            cert_log.debug("{} - loss: {:.10f}".format(state_itt, loss_v))
                            
                        loss.backward()
                        for opt in optimizer:
                            opt.step()

        #best_nets=copy.deepcopy(learners)        
        learners = copy.deepcopy(best_nets)
        V1, Vdot, circle = best_nets[0].get_all(samples_with_nexts, samples_dot, times) 
        Q1 = best_nets[1](samples_with_nexts) 
        S1 = best_nets[2](samples_with_nexts) 
        R1 = best_nets[3](samples_with_nexts)
        #L1 = best_nets[4](torch.ones_like(samples_with_nexts))
        #L1 = best_nets[4](samples_with_nexts)
        L1 = best_nets[4](samples_dot)
        
        V1 = torch.unsqueeze(V1, 1)
        Vdot = torch.unsqueeze(Vdot, 1)
        Q1 = torch.unsqueeze(Q1, 1)
        #S1 = torch.unsqueeze(S1, 1)
        L = L1
        samples = torch.unsqueeze(samples, 2)


        V2 = best_nets[0](states_only)
        Q2 = best_nets[1](states_only)
        S2 = best_nets[2](states_only)
        R2 = best_nets[3](states_only)[:i1-idot1]
        
        V2 = torch.unsqueeze(V2, 1)
        Q2 = torch.unsqueeze(Q2, 1)[:i1-idot1]
        S2 = S2[:i1-idot1]
        
        V_SG = V2[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
        V_D = V2[:i1-idot1]
        V_I = V2[i1-idot1:i1+i2-idot1-idot2]
        V_G = V2[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
        beta = V_SG.min()


        #nexts = (f_samples.mT+torch.bmm(g_samples.mT,-torch.bmm(S1,torch.inverse(R1)))).mT 
        u_samples = torch.arange(-1, 1.01, 0.02)
        nexts = (f_samples.mT+torch.bmm(g_samples.mT,u_samples.unsqueeze(1).repeat(10,1,1).mT)).mT 
        #nexts = states_only[:i1-idot1] 
        V_next = torch.vstack([learners[0](n) for n in nexts]) 
        #V_next = torch.learners[0](nexts)
        V_next = torch.unsqueeze(V_next, 2)
        #L_next = learners[4](torch.ones_like(nexts))
        #L_next = learners[4](torch.ones_like(nexts))

        #xnext_term = torch.min(torch.bmm(L_next.mT, nexts)-V_next)
        xnext_term = 0
        L_next = learners[4](nexts)

        #nexts = states_only[:i1-idot1] 
        #V_next = best_nets[0](nexts)
        #V_next = torch.unsqueeze(V_next, 1)
        #L_next = best_nets[4](torch.ones_like(nexts))
        #xnext_term = torch.min(torch.bmm(L_next.mT, nexts)-V_next)
        
        #L_next = best_nets[4](nexts)

        losses, learn_accuracy = self.compute_loss(V1, Vdot, V_next, Q1, S1, f_samples, g_samples, samples_with_nexts, samples_dot, nexts, L, L_next, R1, Sind, xnext_term)
        #losses, learn_accuracy = self.compute_loss(V1, Vdot, V_next, Q1, S1, f_samples, g_samples, samples_with_nexts, samples_dot, nexts, L, L_next, R1, Sind, xnext_term)
        #losses, learn_accuracy = self.compute_loss(V1, Vdot, Q1, S1, f_samples, g_samples, samples_with_nexts, samples_dot, nexts, L, R1, Sind, xnext_term)
        
        loss,_ = self.compute_state_loss(Q2, S2, R2, V_D, V_G, V_I, beta)
        
        #V_D = V[:i1-idot1]
        #V_SG = V[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
        #V_G = V[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
        
        #beta = V_SG.min()
        losses = relu(losses) + loss
        max_loss = torch.max(losses, 0)
        ind_max = max_loss[1].item()
        max_loss = max_loss[0]
        
        #if max_loss <= best_loss:
        best_loss = max_loss 
        print("Loss is {:.10f}".format(best_loss))
        supp_samples = supp_samples.union(set([ind_max]))
        #else:
        #    if best_supp_defd:
        #        supp_samples = supp_samples.union(best_supp_sample)
        supp_samples.discard(-1)
        log_loss_acc(t, max_loss, learn_accuracy, learners[0].verbose)
        return {ScenAppStateKeys.loss: max_loss.detach(), "best_loss":best_loss, "best_net":best_nets, "new_supps": supp_samples}

    def get_violations(self, nets, S, state_data):
        violated = 0
        true_violated = 0
        
        for i, (traj, traj_deriv, time, f, g) in enumerate(zip(S["states"], S["derivs"], S["times"], S["f_vals"], S["g_vals"])):
            
            traj, traj_deriv, time, f, g = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32), torch.tensor(f, dtype=torch.float32), torch.tensor(g, dtype=torch.float32)
            
            valid_inds = torch.where(self.D[XD].check_containment(traj))
            traj = traj[valid_inds]
            traj_deriv = traj_deriv[valid_inds]
            time = time[valid_inds]
            valid_inds = valid_inds[0]
            f = f[:,valid_inds]
            g = g[:,valid_inds]

            traj = torch.unsqueeze(traj, 1)
            traj_deriv = torch.unsqueeze(traj_deriv, 1)
            V1, Vdot, circle = nets[0].get_all(traj, traj_deriv, time) 
            Q1= nets[1](traj) 
            S1= nets[2](traj)
            R1 = nets[3](traj)
            #L1 = nets[4](traj)
            L1 = nets[4](traj_deriv)
            
            V1 = torch.unsqueeze(V1, 1)
            Q1 = torch.unsqueeze(Q1, 1)
            #S1 = torch.unsqueeze(S1, 1)
            #L = torch.unsqueeze(L1, 1)
            L=L1
            Vdot = torch.unsqueeze(Vdot, 1)
            
            f = torch.unsqueeze(f.T, 2).mT
            g = torch.unsqueeze(g.T, 2).mT
            
            #V_D = V[:i1-idot1]
            #V_I = V[i1-idot1:i1+i2-idot1-idot2]
            #V_SG = V[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
            #V_G = V[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
            Sind = {"lie":[torch.arange(len(traj))]}
            #beta = V_SG.min()
            #nexts = state_data["lie"] 
            nexts = traj_deriv
            V_next = nets[0](nexts)
            V_next = torch.unsqueeze(V_next, 1)
            L_next = nets[4](nexts)
            #xnext_term = torch.min(torch.bmm(L_next.mT, nexts)-V_next)
            xnext_term = torch.tensor([0.])

            #losses, learn_accuracy = self.compute_loss(V1, Q1, S1, f, g, traj, traj_deriv, L, R1, Sind, xnext_term)
            losses, learn_accuracy = self.compute_loss(V1, Vdot, V_next, Q1, S1, f, g, traj, traj_deriv, nexts, L, L_next, R1, Sind, xnext_term)
            
            #losses, learn_accuracy = self.compute_loss(V1, Vdot, V_next.unsqueeze(1).unsqueeze(1), Q1, S1, f, g, traj, traj_deriv, nexts.unsqueeze(1), L, L_next.unsqueeze(1), R1, Sind, xnext_term)
            #losses, learn_accuracy = self.compute_loss(Vdot, Q1, S1, f, g, traj, traj_deriv, L, R1, Sind)
            
            goal_inds = torch.where(self.D[XG].check_containment(traj))
            if len(goal_inds) == 0:
                true_violated += 1
            # We should check for value violations, but currently don't
            if any(losses > 0):
                violated += 1
        return violated, true_violated


class Practical_Lyapunov(Certificate):
    """
    Certificies stability for CT and DT models
    bool LLO: last layer of ones in network
    XD: Symbolic formula of domain
    XG: Goal region (around origin)
    """

    bias = False

    def __init__(self, domains, config: ScenAppConfig) -> None:
        self.domain = domains[XD]
        self.llo = config.LLO
        self.control = config.CTRLAYER is not None
        self.D = config.DOMAINS
        self.beta = None
        self.T = config.SYSTEM.time_horizon
        self.config = config

    def compute_state_loss(
            self, 
            V_I: torch.Tensor, 
            V_G: torch.Tensor,
            V_D: torch.Tensor,
            V_SD: torch.Tensor,
            V_D_lie: torch.Tensor,
            beta: torch.Tensor,
            Vdot: torch.Tensor, 
            indices: list,
            supp_samples: set,
    ) -> tuple[torch.Tensor, dict]:
        """_summary_

        Args:
            V (torch.Tensor): Lyapunov samples over domain
            Vdot (torch.Tensor): Lyapunov derivative samples over domain
            circle (torch.Tensor): Circle

        Returns:
            tuple[torch.Tensor, float]: loss and accuracy
        """
        
        relu = torch.nn.ReLU()
        
        init_loss = V_I
        border_loss = -V_SD
        goal_loss = V_G-(V_I.min()+V_D.min())/2#minus since V_I<0
        state_loss = -V_D+beta
        
        margin = 1e-5
        
        init_con = relu(init_loss+margin).mean()
        border_con = relu(border_loss+margin).mean()
        state_con = relu(state_loss+margin).mean()
        goal_con = relu(goal_loss+margin).mean()

        psi_s = state_con+border_con+init_con+goal_con
        return psi_s

    def compute_loss(
            self, 
            V_I: torch.Tensor, 
            V_G: torch.Tensor,
            V_D: torch.Tensor,
            V_SD: torch.Tensor,
            V_D_lie: torch.Tensor,
            beta: torch.Tensor,
            Vdot: torch.Tensor, 
            indices: list,
            supp_samples: set,
    ) -> tuple[torch.Tensor, dict]:
        """_summary_

        Args:
            V (torch.Tensor): Lyapunov samples over domain
            Vdot (torch.Tensor): Lyapunov derivative samples over domain
            circle (torch.Tensor): Circle

        Returns:
            tuple[torch.Tensor, float]: loss and accuracy
        """

        
        relu = torch.nn.ReLU()
        
        init_loss = V_I
        border_loss = -V_SD
        goal_loss = V_G-V_I.min()
        #goal_loss = V_G-(V_I.min()+V_D.min())/2#minus since V_I<0 #this gives better convergence and epsilon for nonabsorbing, but prefer to have it only in the warm start since no theoretical basis for it...
        state_loss = -V_D+beta
        
        margin = 1e-5
        
        init_con = relu(init_loss+margin).mean()
        
        border_con = relu(border_loss+margin).mean()
        state_con = relu(state_loss+margin).mean()
        goal_con = relu(goal_loss+margin).mean()
        psi_s = state_con+border_con+init_con+goal_con
        req_diff = ((V_I.max()-beta)/self.T)

        # Code below for trying to get samples before V<beta
        Vdot_selected = []
        selected_inds = []
        curr_ind = 0
        for inds in indices["lie"]:
            try:
                final_ind = inds[0]+torch.where(V_D_lie[inds]<beta)[0][0] 
            except IndexError:
                final_ind = inds[-1]+1
            selected = range(inds[0],final_ind)
            selected_inds.append(range(curr_ind,curr_ind+len(selected))) 
            curr_ind += len(selected)
            Vdot_selected.append(Vdot[selected])
        Vdot_selected = torch.hstack(Vdot_selected)
        lie_loss = Vdot_selected+relu(req_diff)
        if psi_s != 0:
            lie_loss = relu(lie_loss)
        
        valid_Vdot = True
        if len(lie_loss) == 0:
            losses = {-1: psi_s}
            valid_Vdot = False
        

        if valid_Vdot:
            supp_max = torch.tensor([-1.])
            ind_lie_max = lie_loss.argmax()
            
            sub_sample = -1
            
            #for i, elem in enumerate(selected_inds):
            #    if ind_lie_max in elem:
            #        sub_sample = i
            #        break
            for ind in supp_samples:
                inds = selected_inds[ind]
                if len(inds) > 0:
                    supp_max = torch.max(supp_max, lie_loss[inds].max())
            supp_loss = supp_max
        
            lie_losses = {}
            if supp_loss != -1:
                for i, elem in enumerate(selected_inds):
                    elem_lie_loss = lie_loss[elem].max()
                    if elem_lie_loss >= supp_max:
                        lie_losses[i] = elem_lie_loss
                    #if ind_lie_max in elem:
                    #    sub_sample = i
                    #    break
                
                supp_loss = supp_max
                losses = {k: lie_losses[k]+psi_s for k in lie_losses} 
            else:
                lie_max = lie_loss.max()
                ind_lie_max = lie_loss.argmax()
                
                for i, elem in enumerate(selected_inds):
                    if ind_lie_max in elem:
                        losses = {i: lie_max+psi_s}
                        break
        else:
            supp_loss = 0
        if supp_loss != -1:
            supp_loss = supp_loss + psi_s
        goal_accuracy = (V_G<V_I.min()).count_nonzero().item()/len(V_G)
        dom_accuracy = (V_D>beta).count_nonzero().item()/len(V_D)
        if len(Vdot_selected) > 0:
            lie_accuracy = (Vdot_selected <= -req_diff).count_nonzero().item()/len(Vdot_selected)
        else:
            lie_accuracy = 0
        accuracy = {"goal_acc": goal_accuracy * 100, "domain_acc" : dom_accuracy*100, "lie_acc" :lie_accuracy*100}

        return losses, supp_loss, accuracy

    def learn(
        self,
        learner: learner.LearnerNN,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        times: list,
        best_loss: float,
        best_net: learner.LearnerNN,
        f_torch=None,
        discrete=False
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """
        torch.set_num_threads(self.config.N_THREADS)

        batch_size = len(S[XD])
        learn_loops = 1000
        samples = S[XD]
        
        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]

        i3 = S[XG_BORDER].shape[0]
        idot3 = len(Sdot[XG_BORDER])

        i4 = S[XG].shape[0]
        idot4 = len(Sdot[XG])

        idot5 = len(Sdot[XS_BORDER])

        samples = torch.cat([S[XD], S[XI], S[XG_BORDER],  S[XG], S[XS_BORDER]])

        samples_dot = Sdot[XD]

        samples_with_nexts = samples[:idot1]
        states_only = torch.cat([samples[idot1:i1], samples[i1+idot2:i1+i2], samples[i1+i2+idot3:i1+i2+i3], samples[i1+i2+i3+idot4:i1+i2+i3+i4], samples[i1+i2+i3+i4+idot5:]])
        times = times[XD]

        supp_samples = set()
        state_sol = False
        best_supp_defd = False
        for t in range(learn_loops):
            
            optimizer.zero_grad()
            if self.control:
                samples_dot = f_torch(samples)

            if state_sol:
                V1, Vdot, circle = learner.get_all(samples_with_nexts, samples_dot, times) 
                V2 = learner(states_only)
                V = V2
                V_D = V[:i1-idot1]
                V_I = V[i1-idot1:i1+i2-idot1-idot2]
                V_SG = V[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                V_G = V[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                V_SD = V[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                beta = V_SG.min()
                losses, supp_loss, learn_accuracy = self.compute_loss(V_I, V_G, V_D, V_SD, V1, beta, Vdot, Sind, supp_samples)
                
                sorted_keys = sorted(losses, key=losses.get, reverse=True)
                max_loss = losses[sorted_keys[0]]
                if max_loss < best_loss:
                    best_supp_defd = True
                    best_supp_sample = set([sorted_keys[0]])
                    best_loss = max_loss
                    best_net = copy.deepcopy(learner)
                    best_net.beta = beta.item()
                #if loss <= 0:
                #    break
                if discrete:
                    if max_loss <= 0:
                        supp_samples = supp_samples.union(set([sorted_keys[0]]))
                        break

                if (max_loss-best_loss) >= 1e-2: 
                    if sorted_keys[0] in supp_samples:
                        break
                    else:
                        supp_samples = supp_samples.union(set([sorted_keys[0]]))

                if t % 100 == 0 or t == learn_loops - 1:
                    log_loss_acc(t, max_loss, learn_accuracy, learner.verbose)
                if supp_loss != -1:
                    optimizer.zero_grad()
                    supp_loss.backward(retain_graph=True)
                    supp_grads = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                    for k in sorted_keys:
                        optimizer.zero_grad()
                        losses[k].backward(retain_graph=True)
                        grads = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                        inner = torch.inner(grads, supp_grads)
                        #if torch.abs(supp_loss-prev_supp_loss) < 1e-10: #convergence of support loss check
                        if inner <= 0:
                            supp_samples = supp_samples.union(set([k]))
                            break
                else:
                    supp_samples = supp_samples.union(set([sorted_keys[0]]))
                optimizer.step()
            else:
                state_itt = 0
                while True:
                    optimizer.zero_grad()
                    V1, Vdot, circle = learner.get_all(samples_with_nexts, samples_dot, times) 
                    V2 = learner(states_only)
                    V = V2
                    V_D = V[:i1-idot1]
                    V_I = V[i1-idot1:i1+i2-idot1-idot2]
                    V_SG = V[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
                    V_G = V[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                    V_SD = V[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                    beta = V_SG.min()
                    state_itt += 1
                    loss = self.compute_state_loss(V_I, V_G, V_D, V_SD, V1, beta, Vdot, Sind, supp_samples)
                    if loss == 0:
                        state_sol=True
                        break
                    else:
                        if state_itt % 1000 == 0:
                            loss_v = loss.item() if hasattr(loss, "item") else loss
                            cert_log.debug("{} - loss: {:.10f}".format(state_itt, loss_v))
                            
                        loss.backward()
                        optimizer.step()
                #loss = self.compute_state_loss(V_I, V_G, V_D, V_SD, V1, beta, Vdot, Sind, supp_samples, convex)
                #if loss == 0:
                #    state_sol = True
                #else:
                #    loss.backward()
                #    optimizer.step()
                
        V1, Vdot, circle = learner.get_all(samples_with_nexts, samples_dot, times)
        V2 = learner(states_only)
        V = V2
        V_D = V[:i1-idot1]
        V_I = V[i1-idot1:i1+i2-idot1-idot2]
        V_SG = V[i1+i2-idot1-idot2:i1+i2+i3-idot1-idot2-idot3]
        V_G = V[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
        V_SD = V[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
        beta = V_SG.min()

        losses, supp_loss, learn_accuracy = self.compute_loss(V_I, V_G, V_D, V_SD, V1, beta, Vdot, Sind, supp_samples)

        if self.control:
            loss = loss + control.cosine_reg(samples, samples_dot)
        max_k = max(losses, key=losses.get)
        max_loss = losses[max_k]
        if losses[max_k] <= best_loss:
            best_loss = losses[max_k]
            best_net = copy.deepcopy(learner)
            supp_samples = supp_samples.union(set([max_k]))
            best_net.beta = beta.item()
        else:
            if best_supp_defd:
                supp_samples = supp_samples.union(best_supp_sample)
        supp_samples.discard(-1)
        return {ScenAppStateKeys.loss: max_loss, "best_loss":best_loss, "best_net":best_net, "new_supps": supp_samples}

    def get_violations(self, V, Vdot, S, Sdot, times, state_data):
        req_diff = (V(state_data["init"]).max()-V(state_data["goal_border"]).min())/self.T
        violated = 0
        true_violated = 0
        for i, (traj, traj_deriv, time) in enumerate(zip(S, Sdot, times)):
            traj, traj_deriv, time = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32)
            
            valid_inds = torch.where(self.D[XD].check_containment(traj))
            traj = traj[valid_inds]
            traj_deriv = traj_deriv[valid_inds]
            time = time[valid_inds]
    
            pred_V = V(traj)
            pred_0 = V(torch.zeros_like(traj))
            pred_Vdot = Vdot(traj, traj_deriv, time)
            non_goal_inds = torch.where(domains.Complement(self.D[XG]).check_containment(traj))
            if len(non_goal_inds) == 0:
                true_violated += 1
            # We should check for value violations, but currently don't
            if any(pred_Vdot[non_goal_inds] > -req_diff):
                violated += 1
        return violated, true_violated

class BarrierAlt(Certificate):
    """
    Certifies Safety of a model  using Lie derivative everywhere.

    Works for continuous and discrete models.

    Arguments:
    domains {dict}: dictionary of string: domains pairs for a initial set, unsafe set and domain


    """

    def __init__(self, domains, config: ScenAppConfig) -> None:
        self.domain = domains[XD]
        self.initial_s = domains[XI]
        self.unsafe_s = domains[XU]
        self.bias = True
        self.D = config.DOMAINS
        self.T=config.SYSTEM.time_horizon
        self.config = config

    def compute_state_loss(
        self,
        B_i: torch.Tensor,
        B_u: torch.Tensor,
        B_d: torch.Tensor,
        Bdot_d: torch.Tensor,
        indices: list,
        supp_samples: set,
    ) -> tuple[torch.Tensor, dict]:
        relu = torch.nn.ReLU()
        
        unsafe_margin = 1e-5
        init_loss = (relu(B_i).mean())
        unsafe_loss = relu(-B_u+unsafe_margin).mean()
        psi_s = init_loss + unsafe_loss
        return psi_s 


    def compute_loss(
        self,
        B_i: torch.Tensor,
        B_u: torch.Tensor,
        B_d: torch.Tensor,
        Bdot_d: torch.Tensor,
        indices: list,
        supp_samples: set,
    ) -> tuple[torch.Tensor, dict]:
        """Computes loss function for Barrier certificate.

        Also computes accuracy of the current model.

        Args:
            B_i (torch.Tensor): Barrier values for initial set
            B_u (torch.Tensor): Barrier values for unsafe set
            B_d (torch.Tensor): Barrier values for domain
            Bdot_d (torch.Tensor): Barrier derivative values for domain

        Returns:
            tuple[torch.Tensor, float]: loss and accuracy
        """
        torch.set_num_threads(self.config.N_THREADS)
        learn_accuracy = (B_i <= 0).count_nonzero().item() + (
            B_u > 0
        ).count_nonzero().item()
        percent_accuracy_init_unsafe = learn_accuracy * 100 / (len(B_u) + len(B_i))
        relu = torch.nn.ReLU()

        req_diff = (B_u.min() - B_i.max())/self.T
        lie_loss = Bdot_d-req_diff
        lie_accuracy = (
            100 * ((Bdot_d < req_diff).count_nonzero()).item() / Bdot_d.shape[0]
        )
        
        unsafe_margin = 1e-5
        init_loss = (relu(B_i).mean())
        unsafe_loss = relu(-B_u+unsafe_margin).mean()
        psi_s = init_loss + unsafe_loss
        
        if psi_s > 0:
            lie_loss = relu(lie_loss)
        
            
        supp_max = torch.tensor([-1.0])
        lie_losses = {}
        #lie_max = lie_loss.max() 
        
        ind_lie_max = lie_loss.argmax()
        
        for ind in supp_samples:
            lie_inds = indices["lie"][ind]
            if len(lie_inds) > 0:
                if lie_loss[lie_inds].max() > supp_max:
                    supp_max = lie_loss[lie_inds].max()
                    supp_max_ind = ind
        
        #sub_sample = -1
        supp_loss = supp_max

        if supp_loss != -1:
            for i, elem in enumerate(indices["lie"]):
                elem_lie_loss = lie_loss[elem].max()
                if elem_lie_loss >= supp_max:
                    lie_losses[i] = elem_lie_loss
                #if ind_lie_max in elem:
                #    sub_sample = i
                #    break
            
            supp_loss = supp_max
            losses = {k: lie_losses[k]+psi_s for k in lie_losses} 
        else:
            lie_max = lie_loss.max()
            ind_lie_max = lie_loss.argmax()
            
            for i, elem in enumerate(indices["lie"]):
                if ind_lie_max in elem:
                    losses = {i: lie_max+psi_s}
                    break

        #loss = loss + psi_s
        if supp_loss != -1:
            supp_loss = supp_loss + psi_s

        accuracy = {
            "acc init unsafe": percent_accuracy_init_unsafe,
            "acc lie": lie_accuracy,
        }
        return losses, supp_loss, accuracy
    
    def learn(
        self,
        learner: learner.LearnerNN,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        times: list,
        best_loss: float,
        best_net: learner.LearnerNN,
        f_torch=None,
        discrete=False,
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """

        learn_loops = 1000
        condition_old = False
        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]
        if type(Sdot[XU]) is not list:
            idot3 = Sdot[XU].shape[0]
        else:
            idot3 = 0
        label_order = [XD, XI, XU]
        samples = torch.cat([S[label] for label in label_order if type(S[label]) is not list])
        samples_with_nexts = torch.cat([samples[:idot1], samples[i1:i1+idot2], samples[i1+i2:i1+i2+idot3]])
        states_only = torch.cat([samples[idot1:i1], samples[i1+idot2:i1+i2], samples[i1+i2+idot3:]])
        times = torch.cat([times[label] for label in label_order if type(times[label]) is not list])
        samples_dot = torch.cat([Sdot[label] for label in label_order if type(Sdot[label]) is not list])
        supp_samples = set()
        state_sol = False
        prev_supp_loss = -1000
        best_supp_defd = False
        for t in range(learn_loops):
            optimizer.zero_grad()


            B, Bdot, _ = learner.get_all(samples_with_nexts, samples_dot, times)
            
            B2 = learner(states_only)
            (
                B_d,
                Bdot_d,
            ) = (
                    B2[:i1-idot1] ,
                Bdot[:idot1],
            )
            B_i = B2[i1-idot1:i1+i2-idot2-idot1]
            B_u = B2[i1+i2-idot1-idot2:]
            if state_sol:
                losses, supp_loss, accuracy = self.compute_loss(B_i, B_u, B_d, Bdot_d, Sind, supp_samples)

                sorted_keys = sorted(losses, key=losses.get, reverse=True)
                max_loss = losses[sorted_keys[0]]
                if max_loss < best_loss:
                    best_supp_defd = True
                    best_supp_sample = set([sorted_keys[0]])
                    best_loss = max_loss
                    best_net = copy.deepcopy(learner)
                #if loss <= 0:
                #    break
                tol = 1e-1
                if discrete:
                    if max_loss <= 0:
                        supp_samples = supp_samples.union(set([sorted_keys[0]]))
                        break

                if (max_loss-best_loss) >= tol: #converged, only occurs for DT if we have ReLU on lie
                    if sorted_keys[0] in supp_samples:
                        break
                    else:
                        supp_samples = supp_samples.union(set([sorted_keys[0]]))

                if (t % int(learn_loops / 10) == 0 or learn_loops - t < 10) or t == 1:
                    log_loss_acc(t, max_loss, accuracy, learner.verbose)
                #grads = []
                # Code below is for non-convex
                if supp_loss != -1:
                    optimizer.zero_grad()
                    max_loss.backward(retain_graph=True)
                    supp_grads = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                    #inners = grads@supp_grads
                    #misaligneds = (inners <= 0).nonzero()
                    #if len(misaligneds) > 0:
                    #    max_sample = sorted_keys[misaligneds[0]]
                    #    supp_samples = supp_samples.union(set([max_sample]))
                    #    optimizer.zero_grad()
                    #    losses[max_sample].backward()
                    for k in sorted_keys:
                        optimizer.zero_grad()
                        losses[k].backward(retain_graph=True)
                        grad = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                        inner = torch.inner(grad, supp_grads)
                        #if torch.abs(supp_loss-prev_supp_loss) < 1e-10: #convergence of support loss check
                        if inner <= 0:
                            supp_samples = supp_samples.union(set([k]))
                            break
                else:
                    supp_samples = supp_samples.union(set([sorted_keys[0]]))
                    optimizer.zero_grad()
                    max_loss.backward()
                prev_supp_loss = supp_loss
                #prev_loss = max_loss.item()
                optimizer.step()
            else:
                state_itt = 0
                while True:
                    optimizer.zero_grad()
                    B, Bdot, _ = learner.get_all(samples_with_nexts, samples_dot, times)
                    
                    B2 = learner(states_only)
                    (
                        B_d,
                        Bdot_d,
                    ) = (
                            B2[:i1-idot1] ,
                        Bdot[:idot1],
                    )
                    B_i = B2[i1-idot1:i1+i2-idot2-idot1]
                    B_u = B2[i1+i2-idot1-idot2:]
                    state_itt += 1
                    loss = self.compute_state_loss(B_i, B_u, B_d, Bdot_d, Sind, supp_samples)
                    if loss == 0:
                        state_sol=True
                        break
                    else:
                        if state_itt % 100 == 0:
                            loss_v = loss.item() if hasattr(loss, "item") else loss
                            cert_log.debug("{} - loss: {:.5f}".format(state_itt, loss_v))
                            
                        loss.backward()
                        optimizer.step()


        B, Bdot, _ = learner.get_all(samples_with_nexts, samples_dot, times)
        B2 = learner(states_only)
        (
            B_d,
            Bdot_d,
        ) = (
                B2[:i1-idot1] ,
            Bdot[:idot1],
        )
        B_i = B2[i1-idot1:i1+i2-idot2-idot1]
        B_u = B2[i1+i2-idot1-idot2:]
        losses, supp_loss, accuracy = self.compute_loss(B_i, B_u, B_d, Bdot_d, Sind, supp_samples)
        
        max_k = max(losses, key=losses.get)
        max_loss = losses[max_k]
        if losses[max_k] <= best_loss:
            best_loss = losses[max_k]
            best_net = copy.deepcopy(learner)
            supp_samples = supp_samples.union(set([max_k]))
        else:
            if best_supp_defd:
                supp_samples = supp_samples.union(best_supp_sample)
        return {ScenAppStateKeys.loss: max_loss, "best_loss":best_loss, "best_net":best_net, "new_supps": supp_samples}

    def get_violations(self, B, Bdot, S, Sdot, times, state_data):
        req_diff = (B(state_data["unsafe"]).min()-B(state_data["init"]).max())/self.T
        true_violated = 0
        violated = 0
        for i, (traj, traj_deriv, time) in enumerate(zip(S, Sdot, times)):
            traj, traj_deriv, time = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32)

            valid_inds = torch.where(self.D[XD].check_containment(traj))
            
            traj = traj[valid_inds]
            traj_deriv = traj_deriv[valid_inds]
            time = time[valid_inds]

            initial_inds = torch.where(self.D[XI].check_containment(traj))
            unsafe_inds = torch.where(self.D[XU].check_containment(traj))
            pred_B_i = B(traj[initial_inds])
            pred_B_u = B(traj[unsafe_inds])
            pred_B_dots = Bdot(traj, traj_deriv, time)
            if any(self.D[XU].check_containment(traj)):
                true_violated += 1
            #if (any(pred_B_i >= 0) or
            #        any(pred_B_u <= 0)):
            #    raise ValueError("Value violation!")
            if any(pred_B_dots > req_diff):
                violated += 1
                continue
        return violated, true_violated



class RWS(Certificate):
    r"""Certificate to satisfy a reach-while-stay property.

    Reach While stay must satisfy:
    forall x in XI, V <= 0,
    forall x in boundary of XS, V > 0,
    forall x in A \ XG, dV/dt < 0
    A = {x \in XS| V <=0 }

    """

    def __init__(self, domains, config: ScenAppConfig) -> None:
        r"""initialise the RWS certificate
        Domains should contain:
            XI: compact initial set
            XS: compact safe set
            dXS: safe border
            XG: compact goal set
            XD: whole domain

        Data sets for learn should contain:
            SI: points from XI
            SU: points from XD \ XS
            SD: points from XS \ XG (domain less unsafe and goal set)

        """
        self.domain = domains[XD]
        self.initial = domains[XI]
        self.safe = domains[XS]
        self.safe_border = domains[XS_BORDER]
        self.goal = domains[XG]
        self.bias = True
        self.BORDERS = (XS,)
        self.D = config.DOMAINS
        self.T = config.SYSTEM.time_horizon
        self.config = config

    def compute_state_loss(self, V_i, V_u, V_d, V_d_states, V_g, Vdot_d, beta, indices, supp_samples):
        margin = 1e-5
        margin_lie = 0.0
        acc_init = (V_i <= -margin).count_nonzero().item()*100/len(V_i)
        acc_unsafe = (V_u >= margin).count_nonzero().item()*100/len(V_u)
        acc_domain = (V_d_states > beta).count_nonzero().item()*100/len(V_d_states)
        relu = torch.nn.ReLU()

        Vdot_selected = []
        selected_inds = []
        curr_ind = 0
        
        init_loss = relu(V_i + margin).mean()
        unsafe_loss = relu(-V_u + margin).mean()
        state_loss = relu(-V_d_states + beta+margin).mean()
        goal_loss = relu(V_g-(V_i.min()+V_d_states.min())/2+margin).mean()
        
        psi_s = init_loss+unsafe_loss+state_loss+goal_loss
        accuracy = {
        "acc init": acc_init,
        "acc unsafe": acc_unsafe,
        "acc domain": acc_domain,
        }
        return psi_s, accuracy

    def compute_loss(self, V_i, V_u, V_d, V_d_states, V_g, Vdot_d, beta, indices, supp_samples):
        # V_d must match Vdot_d
        margin = 1e-5
        margin_lie = 0.0
        acc_init = (V_i <= -margin).count_nonzero().item()*100/len(V_i)
        acc_unsafe = (V_u >= margin).count_nonzero().item()*100/len(V_u)
        acc_domain = (V_d_states > beta).count_nonzero().item()*100/len(V_d_states)
        relu = torch.nn.ReLU()

        Vdot_selected = []
        selected_inds = []
        Vdot_unselected = []
        unselected_inds = []
        curr_ind = 0
        curr_un_ind = 0

        init_loss = relu(V_i + margin).mean()
        unsafe_loss = relu(-V_u + margin).mean()
        state_loss = relu(-V_d_states + beta+margin).mean()
        goal_loss = relu(V_g-V_i.min()+margin).mean()#minus since V_I<0
        
        psi_s = init_loss+unsafe_loss+state_loss+goal_loss
        
        for inds in indices["lie"]:
            try:
                final_ind = inds[0]+torch.where(V_d[inds]<beta)[0][0] 
            except IndexError:
                final_ind = inds[-1]+1
            selected = range(inds[0],final_ind)
            unselected = range(final_ind, inds[-1])
            selected_inds.append(range(curr_ind,curr_ind+len(selected))) 
            unselected_inds.append(range(curr_un_ind, curr_un_ind+len(unselected)))

            curr_ind += len(selected)
            curr_un_ind += len(unselected)

            Vdot_selected.append(Vdot_d[selected])
            
            Vdot_unselected.append(Vdot_d[unselected])

        Vdot_selected = torch.hstack(Vdot_selected)
        Vdot_unselected = torch.hstack(Vdot_unselected)

        req_diff = relu((V_i.max()-beta)/self.T)
        
        lie_loss = Vdot_selected+req_diff
        
        if psi_s > 0:
            lie_loss = relu(lie_loss)

        req_diff_2 = relu((V_u.min()-beta)/self.T)

        barr_lie_loss=Vdot_unselected-req_diff_2
        
        if psi_s > 0:
            barr_lie_loss = relu(barr_lie_loss)

        valid_Vdot = True
        if len(lie_loss) == 0:
            lie_accuracy = 0.0
            loss = 0.0
            # plus 0.1 so this doesn't accidentally lead to loss = 0
            supp_loss = -1
            valid_Vdot = False

        if valid_Vdot:

            # this might need changing in case there are points in the unsafe or goal set?
            # ensure no goal states in domain data (see rwa_2 for example)
            lie_accuracy=(((Vdot_selected <= -req_diff).count_nonzero()).item() * 100 / Vdot_selected.shape[0]
            )
            supp_max = torch.tensor([-1.0])
            losses = {}
            lie_losses = {}

            for ind in supp_samples:
                lie_sel_inds = selected_inds[ind]
                lie_unsel_inds = unselected_inds[ind]
                if len(lie_sel_inds) > 0:
                    supp_max = torch.max(supp_max, lie_loss[lie_sel_inds].max())
                #adjusted_inds = torch.cat([torch.where(lie_index[:,0] == elem)[0] for elem in lie_inds])
                if len(lie_unsel_inds) > 0:
                    supp_max = torch.max(supp_max, barr_lie_loss[lie_unsel_inds].max())
            supp_loss = supp_max 
            
            for i, (sel_inds, unsel_inds) in enumerate(zip(selected_inds, unselected_inds)):
                if supp_loss != -1:
                    if len(sel_inds) > 0:
                        elem_r_loss = lie_loss[sel_inds].max()
                    else:
                        elem_r_loss = torch.tensor([-1.0])
                    if len(unsel_inds) > 0:
                        elem_barr_loss = barr_lie_loss[unsel_inds].max()
                    else:
                        elem_barr_loss = torch.tensor([-1.0])

                    elem_lie_loss = torch.max(elem_r_loss, elem_barr_loss)
                    if elem_lie_loss >= supp_max:
                        lie_losses[i] = elem_lie_loss
                    losses = {k: lie_losses[k]+psi_s for k in lie_losses} 
                else:

                    lie_r_max = lie_loss.max()
                    lie_b_max = barr_lie_loss.max()
                    if lie_r_max > lie_b_max:
                        ind_lie_max = lie_loss.argmax()
                        lie_max = lie_r_max
                        for i, elem in enumerate(selected_inds):
                            if ind_lie_max in elem:
                                losses = {i: lie_max+psi_s}
                                break
                    else:
                        ind_lie_max = barr_lie_loss.argmax()
                        lie_max = lie_b_max
                        for i, elem in enumerate(unselected_inds):
                            if ind_lie_max in elem:
                                losses = {i: lie_max+psi_s}
                                break
        else:
            supp_loss = 0 
            losses = {-1: psi_s}
        if supp_loss != -1:
            supp_loss = supp_loss + psi_s

        accuracy = {
            "acc init": acc_init,
            "acc unsafe": acc_unsafe,
            "acc domain": acc_domain,
            "acc lie": lie_accuracy,
        }

        return losses, supp_loss, accuracy

    def learn(
        self,
        learner: learner.LearnerNN,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        times: list,
        best_loss: float,
        best_net: learner.LearnerNN,
        f_torch = None,
        discrete=False,
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """
        torch.set_num_threads(self.config.N_THREADS)
        
        assert len(S) == len(Sdot)

        learn_loops = 1000
        condition_old = False
        i1 = S[XD].shape[0]
        idot1 = Sdot[XD].shape[0]
        i2 = S[XI].shape[0]
        idot2 = Sdot[XI].shape[0]
        
        i3 = S[XG].shape[0]
        idot3 = 0
        if type(Sdot[XS_BORDER]) is not list:
            idot4 = Sdot[XS_BORDER].shape[0]
        else:
            idot4 = 0
        i4 = S[XS_BORDER].shape[0]

        idot5 = len(Sdot[XG_BORDER])

        label_order = [XD, XI, XG, XS_BORDER, XG_BORDER]
        samples = torch.cat([S[label] for label in label_order if type(S[label]) is not list])

        samples_dot = Sdot[XD]
        samples_with_nexts = S[XD][:idot1]
        states_only = torch.cat([samples[idot1:i1], samples[i1+idot2:i1+i2], samples[i1+i2+idot3:i1+i2+i3], samples[i1+i2+i3+idot4:i1+i2+i3+i4], samples[i1+i2+i3+i4+idot5:]])
        times = torch.cat([times[label] for label in label_order if type(times[label]) is not list])
        supp_samples = set()
        state_sol = False
        best_supp_defd = False
        for t in range(learn_loops):
            optimizer.zero_grad()

            B_d, Bdot_d, _ = learner.get_all(samples_with_nexts, samples_dot, times[:idot1])

            B = learner(states_only)
            
            B_d_states = B[:i1-idot1]
            B_i = B[i1-idot1 : i1 + i2-idot1-idot2]
            B_g = B[i1 + i2-idot1-idot2 :i1+i2+i3-idot1-idot2-idot3]
            B_u = B[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
            B_sg = B[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
            beta = B_sg.min()
            
            if state_sol:
            
                losses, supp_loss, accuracy = self.compute_loss(B_i, B_u, B_d, B_d_states, B_g, Bdot_d, beta, Sind, supp_samples)
                
                sorted_keys = sorted(losses, key=losses.get, reverse=True)
                max_loss = losses[sorted_keys[0]]
                if max_loss < best_loss:
                    best_supp_defd = True
                    best_supp_sample = set([sorted_keys[0]])
                    best_loss = max_loss
                    best_net = copy.deepcopy(learner)
                    best_net.beta = beta.item()
                if discrete:
                    if max_loss <= 0:
                        supp_samples = supp_samples.union(set([sorted_keys[0]]))
                        break

                if (max_loss-best_loss) >= 1e-1: #converged, only occurs for DT if we have ReLU on lie
                    if sorted_keys[0] in supp_samples:
                        break
                    else:
                        supp_samples = supp_samples.union(set([sorted_keys[0]]))
                

                if (t-1) % int(learn_loops / 100) == 0 or learn_loops - t < 10:

                    log_loss_acc(t, max_loss, accuracy, learner.verbose)
                
                if supp_loss != -1:
                    optimizer.zero_grad()
                    supp_loss.backward(retain_graph=True)
                    supp_grads = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                    for k in sorted_keys:
                        optimizer.zero_grad()
                        losses[k].backward(retain_graph=True)
                        grads = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                        inner = torch.inner(grads, supp_grads)
                        #if torch.abs(supp_loss-prev_supp_loss) < 1e-10: #convergence of support loss check
                        if inner <= 0:
                            supp_samples = supp_samples.union(set([k]))
                            break
                else:
                    supp_samples = supp_samples.union(set([sorted_keys[0]]))
                    optimizer.zero_grad()
                    max_loss.backward()
                optimizer.step()
            else:
                state_itt = 0
                while True:
                    optimizer.zero_grad()
                    B_d, Bdot_d, _ = learner.get_all(samples_with_nexts, samples_dot, times[:idot1])

                    B = learner(states_only)
                    
                    B_d_states = B[:i1-idot1]
                    B_i = B[i1-idot1 : i1 + i2-idot1-idot2]
                    B_g = B[i1 + i2-idot1-idot2 :i1+i2+i3-idot1-idot2-idot3]
                    B_u = B[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
                    B_sg = B[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]
                    beta = B_sg.min()
                    state_itt += 1
                    state_loss, accuracy = self.compute_state_loss(B_i, B_u, B_d, B_d_states, B_g, Bdot_d, beta, Sind, supp_samples)
                    if state_loss == 0:
                        state_sol = True
                        break
                    else:
                        state_loss.backward()
                        optimizer.step()
                        if state_itt % 100 == 0:
                            loss_v = state_loss.item() if hasattr(state_loss, "item") else state_loss
                            cert_log.debug("{} - loss: {:.5f}".format(state_itt, loss_v))
                            
        B_d, Bdot_d, _ = learner.get_all(samples_with_nexts, samples_dot, times[:idot1])
        B = learner(states_only)
        B_d_states = B[:i1-idot1]
        B_i = B[i1-idot1:i1+i2-idot2-idot1]
        B_g = B[i1 + i2-idot1-idot2 :i1+i2+i3-idot1-idot2-idot3]
        B_u = B[i1+i2+i3-idot1-idot2-idot3:i1+i2+i3+i4-idot1-idot2-idot3-idot4]
        B_sg = B[i1+i2+i3+i4-idot1-idot2-idot3-idot4:]

        beta = B_sg.min()
        losses, supp_loss, accuracy = self.compute_loss(B_i, B_u, B_d, B_d_states, B_g, Bdot_d, beta, Sind, supp_samples)
        max_k = max(losses, key=losses.get)
        max_loss = losses[max_k]
        if losses[max_k] <= best_loss:
            best_loss = losses[max_k]
            best_net = copy.deepcopy(learner)
            supp_samples = supp_samples.union(set([max_k]))
            best_net.beta = beta.item()
        else:
            if best_supp_defd:
                supp_samples = supp_samples.union(best_supp_sample)
        return {ScenAppStateKeys.loss: max_loss, "best_loss":best_loss, "best_net":best_net, "new_supps": supp_samples}

    def get_violations(self, B, Bdot, S, Sdot, times, states):
        req_diff = (B(states["init"]).max()-B(states["goal"]).min())/self.T
        true_violated = 0
        violated = 0
        for i, (traj, traj_deriv, time) in enumerate(zip(S, Sdot, times)):
            traj, traj_deriv, time = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32)
            initial_inds = torch.where(self.D[XI].check_containment(traj))

            goal_inds = torch.where(self.D[XG].check_containment(traj))


            V_d = B(traj)

            pred_B_dots = Bdot(traj, traj_deriv, time)
            
            goal_inds = torch.where(self.D[XG].check_containment(traj))[0]
            if not all(self.D[XS].check_containment(traj)) or not any(self.D[XG].check_containment(traj)):
                true_violated += 1
            lie_inds = torch.nonzero(V_d <= 0)
            if any(self.D[XG].check_containment(traj)):
                lie_inds = [ind.item() for ind in lie_inds if ind not in goal_inds]
            if any(pred_B_dots[lie_inds] > req_diff):
                violated += 1
                continue
        return violated, true_violated


    @staticmethod
    def _assert_state(domains, data):
        domain_labels = set(domains.keys())
        data_labels = set(data.keys())
        _set_assertion(
            set([XD, XI, XS, XS_BORDER, XG]), domain_labels, "Symbolic Domains"
        )
        _set_assertion(set([XD, XI, XU]), data_labels, "Data Sets")


class RSWS(RWS):
    r"""Reach and Stay While Stay Certificate

    Firstly satisfies reach while stay conditions, given by:
        forall x in XI, V <= 0,
        forall x in boundary of XS, V > 0,
        forall x in A \ XG, dV/dt < 0
        A = {x \in XS| V <=0 }

    http://arxiv.org/abs/1812.02711
    In addition to the RWS properties, to satisfy RSWS:
    forall x in border XG: V > \beta
    forall x in XG \ int(B): dV/dt <= 0
    B = {x in XS | V <= \beta}
    Best to ask SMT solver if a beta exists such that the above holds -
    but currently we don't train for this condition.

    Crucially, this relies only on the border of the safe set,
    rather than the safe set itself.
    Since the border must be positive (and the safe invariant negative), this is inline
    with making the complement (the unsafe set) positive. Therefore, the implementation
    requires an unsafe set to be passed in, and assumes its border is the same of the border of the safe set.
    """

    def __init__(self, domains, config: ScenAppConfig) -> None:
        r"""initialise the RSWS certificate
        Domains should contain:
            XI: compact initial set
            XS: compact safe set
            dXS: safe border
            XG: compact goal set
            XD: whole domain

        Data sets for learn should contain:
            SI: points from XI
            SU: points from XD \ XS
            SD: points from XS \ XG (domain less unsafe and goal set)

        """
        raise NotImplementedError #This class currently not implemented
        self.domain = domains[XD]
        self.initial = domains[XI]
        self.safe = domains[XS]
        self.safe_border = domains[XS_BORDER]
        self.goal = domains[XG]
        self.goal_border = domains[XG_BORDER]
        self.BORDERS = (XS, XG)
        self.bias = True
        self.D = config.DOMAINS
        self.T = config.SYSTEM.time_horizon

    def compute_beta_loss(self, beta, V_g_border_min, V_g, Vdot_g, V_d, indices, supp_samples):
        """Compute the loss for the beta condition
        :param beta: the guess value of beta based on the min of V of XG_border
        :param V_d: the value of V at points in the goal set
        :param Vdot_d: the value of the lie derivative of V at points in the goal set"""
        lie_index = torch.nonzero(V_g <= V_g_border_min)
        
        relu = torch.nn.ReLU()

        req_diff = relu(V_g_border_min-beta)/self.T

        if lie_index.nelement() != 0:
            beta_lie = relu(torch.index_select(Vdot_g, dim=0, index=lie_index[:, 0])-req_diff)
            accuracy = (beta_lie <= 0).count_nonzero().item() * 100 / beta_lie.shape[0]
            supp_max = torch.tensor([-1.0])
            lie_max = beta_lie.max()
            ind_lie_max = beta_lie.argmax()
            beta_loss = lie_max
            sub_sample = -1
            for i, elem in enumerate(indices["lie"]):
                if lie_index[ind_lie_max, 0] in elem:
                    sub_sample = i
                    break
            for ind in supp_samples:
                lie_inds = indices["lie"][ind]
                adjusted_inds = torch.cat([torch.where(lie_index[:,0] == elem)[0] for elem in lie_inds])
                if len(adjusted_inds) > 0:
                    supp_max = torch.max(supp_max, beta_lie[adjusted_inds].max())
            supp_beta_loss = supp_max
            new_sub_samples = set([sub_sample])
        else:
            # Do we penalise V > beta in safe set, or  V < beta in goal set?
            beta_loss = torch.Tensor([0])
            supp_beta_loss = -1 
            new_sub_samples = set()

        return beta_loss, supp_beta_loss, new_sub_samples

    def learn(
        self,
        learner: learner.LearnerNN,
        optimizer: Optimizer,
        S: list,
        Sdot: list,
        Sind: list,
        times: list,
        best_loss: float,
        best_net: learner.LearnerNN,
        f_torch=None,
        discrete = False,
    ) -> dict:
        """
        :param learner: learner object
        :param optimizer: torch optimiser
        :param S: dict of tensors of data
        :param Sdot: dict of tensors containing f(data)
        :return: --
        """
        assert len(S) == len(Sdot)

        learn_loops = 1000
        
        lie_indices = Sdot[XD].shape[0], S[XD].shape[0]
        lie_dot_indices = 0, Sdot[XD].shape[0]

        init_indices = lie_indices[1]+Sdot[XI].shape[0], lie_indices[1] + S[XI].shape[0]

        unsafe_indices = init_indices[1]+len(Sdot[XU]), init_indices[1] + S[XU].shape[0]

        goal_border_indices = (
            unsafe_indices[1] + len(Sdot[XG_BORDER]),
            unsafe_indices[1] + S[XG_BORDER].shape[0],
        )

        goal_indices = (
            goal_border_indices[1]+len(Sdot[XG]),
            goal_border_indices[1] + S[XG].shape[0],
        )

        goal_dot_indices = goal_border_indices[1], goal_indices[0]
        # Setting label order allows datasets to be passed in any order
        label_order = [XD, XI, XU, XG_BORDER, XG]
        lie_label_order = [XD, XG] # make sure no goal data in XD
        samples = torch.cat([S[label] for label in label_order if type(S[label]) is not list])

        samples_dot = torch.cat([Sdot[label] for label in lie_label_order])
        
        samples_with_nexts = torch.cat([samples[:lie_dot_indices[1]], samples[goal_dot_indices[0]:goal_dot_indices[1]]])
        
        times = torch.cat([times[label] for label in label_order if type(times[label]) is not list])
        supp_samples = set()
        for t in range(learn_loops):
            optimizer.zero_grad()

            V, Vdot, _ = learner.get_all(samples_with_nexts, samples_dot, torch.cat([times[:lie_dot_indices[1]],times[-len(Sdot[XG]):]]))

            (
                V_d,
                gradV_d,
            ) = (V[: lie_dot_indices[1]], Vdot[: lie_dot_indices[1]])

            Vstates = learner(samples)

            V_d_states = Vstates[lie_indices[0]:lie_indices[1]]
            V_i = Vstates[init_indices[0] : init_indices[1]]
            V_u = Vstates[unsafe_indices[0] : unsafe_indices[1]]
            S_dg = samples[goal_border_indices[0] : goal_border_indices[1]]
            V_g = Vstates[goal_indices[0] : goal_indices[1]]
            
            Vdot_g = Vdot[lie_dot_indices[1] :]
            samples_dot_d = samples_dot[: lie_indices[1]]

            beta = learner.compute_minimum(S_dg)[0]+V_g.min()/100
            loss, supp_loss, accuracy, sub_sample  = self.compute_loss(V_i, V_u, V_d, V_d_states, V_g, gradV_d, beta, Sind, supp_samples, convex)

            beta2 = learner.compute_minimum(S_dg)[0]
            #beta_loss, supp_beta_loss, beta_sub_sample = 0, -1, set()
            # converges without beta loss
            beta_loss, supp_beta_loss, beta_sub_sample = self.compute_beta_loss(beta, beta2, V_g, Vdot_g, V_d_states, Sind, supp_samples, convex)
            loss = loss + beta_loss
            #loss = torch.max(loss,beta_loss)
            if supp_loss != -1:
                if supp_beta_loss != -1:   
                    supp_loss = supp_loss + supp_beta_loss
                    sub_sample = sub_sample.union(beta_sub_sample)
            else:
                supp_loss = supp_beta_loss
                sub_sample = beta_sub_sample

            if loss <= best_loss:
                best_loss = loss
                best_net = copy.deepcopy(learner)
                best_net.beta = beta.item()

            if t % int(learn_loops / 10) == 0 or learn_loops - t < 10:
                log_loss_acc(t, loss, accuracy, learner.verbose)

            if convex:
                loss.backward()
            else:
                loss.backward(retain_graph=True)
                grads = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                if supp_loss != -1:
                    optimizer.zero_grad()
                    supp_loss.backward(retain_graph=True)
                    supp_grads = torch.hstack([torch.flatten(param.grad) for param in learner.parameters()])
                    inner = torch.inner(grads, supp_grads)
                    if inner <= 0:
                        supp_samples = supp_samples.union(sub_sample)
                        optimizer.zero_grad()
                        loss.backward()
                else:
                    supp_samples = supp_samples.union(sub_sample)
            optimizer.step()
        V, Vdot, _ = learner.get_all(samples_with_nexts, samples_dot, torch.cat([times[:lie_dot_indices[1]],times[-len(Sdot[XG]):]]))
        (
            V_d,
            gradV_d,
        ) = (V[: lie_dot_indices[1]], Vdot[: lie_dot_indices[1]])


        Vstates = learner(samples)
        
        V_d_states = Vstates[lie_indices[0] : lie_indices[1]]
        V_i = Vstates[init_indices[0] : init_indices[1]]
        V_u = Vstates[unsafe_indices[0] : unsafe_indices[1]]
        S_dg = samples[goal_border_indices[0] : goal_border_indices[1]]
        V_g = Vstates[goal_indices[0] : goal_indices[1]]
        
        Vdot_g = Vdot[lie_dot_indices[1] :]
        samples_dot_d = samples_dot[: lie_indices[1]]
        
        beta = learner.compute_minimum(S_dg)[0]+V_g.min()/100
        
        loss, supp_loss, accuracy, sub_sample  = self.compute_loss(V_i, V_u, V_d, V_d_states, V_g, gradV_d, beta, Sind, supp_samples, convex)

        beta2 = learner.compute_minimum(S_dg)[0]
        beta_loss, supp_beta_loss, beta_sub_sample = self.compute_beta_loss(beta, beta2, V_g, Vdot_g, V_d_states, Sind, supp_samples, convex)
        #loss = torch.max(loss, beta_loss)
        loss = loss + beta_loss

        if loss <= best_loss:
            best_loss = loss
            best_net = copy.deepcopy(learner)
            best_net.beta = beta.item()

        return {ScenAppStateKeys.loss: loss, "best_loss":best_loss, "best_net":best_net, "new_supps":supp_samples}


    def beta_search(self, learner, verifier, C, Cdot, S):
        return learner.compute_minimum(S[XG_BORDER])[0]
    
    def get_violations(self, B, Bdot, S, Sdot, times, states):
        req_diff = (B(states["init"]).max()-B(states["goal"]).min())/self.T
        true_violated = 0
        violated = 0
        for i, (traj, traj_deriv, time) in enumerate(zip(S, Sdot, times)):
            traj, traj_deriv, time = torch.tensor(traj.T, dtype=torch.float32), torch.tensor(np.array(traj_deriv).T, dtype=torch.float32), torch.tensor(time, dtype=torch.float32)

            #valid_inds = torch.where(self.D[XD].check_containment(traj))
            #
            #traj = traj[valid_inds]
            #traj_deriv = traj_deriv[valid_inds]
            #time = time[valid_inds]

            initial_inds = torch.where(self.D[XI].check_containment(traj))
            
            # getting too many violations, need to investigate

            goal_inds = torch.where(self.D[XG].check_containment(traj))


            V_d = B(traj)

            pred_B_dots = Bdot(traj, traj_deriv, time)
            
            goal_inds = torch.where(self.D[XG].check_containment(traj))[0]
            first_goal_ind = goal_inds[0]
            if not all(self.D[XS].check_containment(traj)) or not all(self.D[XG].check_containment(traj[first_goal_ind:])):
                true_violated += 1
            lie_inds = torch.nonzero(V_d <= 0)
            if any(self.D[XG].check_containment(traj)):
                lie_inds = [ind.item() for ind in lie_inds if ind not in goal_inds]
            if any(pred_B_dots[lie_inds] > req_diff):
                violated += 1
                continue
        return violated, true_violated
            


class DoubleCertificate(Certificate):
    """In Devel class for synthesising any two certificates together"""

    def __init__(self, domains, config: ScenAppConfig):
        self.certificate1 = None
        self.certificate2 = None

    def compute_loss(self, C1, C2, Cdot1, Cdot2):
        loss1 = self.certificate1.compute_loss(C1, Cdot1)
        loss2 = self.certificate2.compute_loss(C2, Cdot2)
        return loss1[0] + loss2[0]

    def learn(
        self, learner: tuple, optimizer: Optimizer, S: dict, Sdot: dict, f_torch=None
    ):
        pass

    def get_constraints(self, verifier, C, Cdot) -> Generator:
        """
        :param verifier: verifier object
        :param C: tuple containing SMT formula of Lyapunov function and barrier function
        :param Cdot: tuple containing SMT formula of Lyapunov lie derivative and barrier lie derivative

        """
        C1, C2 = C
        Cdot1, Cdot2 = Cdot
        cert1_cs = self.certificate1.get_constraints(verifier, C1, Cdot1)
        cert2_cs = self.certificate2.get_constraints(verifier, C2, Cdot2)
        for cs in (*cert1_cs, *cert2_cs):
            yield cs


class AutoSets:
    """Class for automatically handing sets for certificates"""

    def __init__(self, XD, certificate: CertificateType) -> None:
        self.XD = XD
        self.certificate = certificate

    def auto(self) -> (dict, dict):
        if self.certificate == CertificateType.DISSIPATIVITY:
            return self.auto_dissipativity()
        if self.certificate == CertificateType.DIRECTCONTROL:
            return self.auto_direct_control()
        elif self.certificate == CertificateType.DIRECTCONTROLBARR:
            return self.auto_direct_control_barr()
        elif self.certificate == CertificateType.DIRECTCONTROLRWA:
            return self.auto_direct_control_rwa()
        elif self.certificate == CertificateType.PRACTICALLYAPUNOV:
            return self.auto_practical_lyap()
        elif self.certificate == CertificateType.SEQUENTIALREACH:
            return self.auto_sequential_reach()
        elif self.certificate == CertificateType.BARRIERALT:
            self.auto_barrier_alt(self.sets)
        elif self.certificate == CertificateType.RWS:
            self.auto_rws(self.sets)
        elif self.certificate == CertificateType.RSWS:
            self.auto_rsws(self.sets)
        elif self.certificate == CertificateType.RAR:
            self.auto_rar(self.sets)

    def auto_lyap(self) -> None:
        domains = {XD: self.XD}
        data = {XD: self.XD._generate_data(1000)}
        return domains, data


def get_certificate(
    certificate: CertificateType, custom_cert=None
) -> Type[Certificate]:
    if certificate == CertificateType.DISSIPATIVITY:
        return Dissipativity
    if certificate == CertificateType.DIRECTCONTROL:
        return Direct_control
    elif certificate == CertificateType.DIRECTCONTROLBARR:
        return Direct_control_barr
    elif certificate == CertificateType.DIRECTCONTROLRWA:
        return Direct_control_RWA
    elif certificate == CertificateType.PRACTICALLYAPUNOV:
        return Practical_Lyapunov
    elif certificate == CertificateType.SEQUENTIALREACH:
        return Sequential_Reach
    elif certificate == CertificateType.BARRIERALT:
        return BarrierAlt
    elif certificate in (CertificateType.RWS, CertificateType.RWA):
        return RWS
    elif certificate in (CertificateType.RSWS, CertificateType.RSWA):
        return RSWS
    elif certificate == CertificateType.RAR:
        return ReachAvoidRemain
    elif certificate == CertificateType.CUSTOM:
        if custom_cert is None:
            raise ValueError(
                "Custom certificate not provided (use ScenAppConfig CUSTOM_CERTIFICATE)))"
            )
        return custom_cert
    else:
        raise ValueError("Unknown certificate type {}".format(certificate))
