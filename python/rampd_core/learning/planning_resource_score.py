"""Hypothesis-conditioned learned sampled occupancy score; NEVER authorization.
Public caller provides all hypotheses, not the realized one. Encoder reuse is
within a single immutable inference cycle. Scores only permute candidate cells.
"""
import math,time
import torch
from .sampled_joint_worlds import sample_joint_assignments
from .task_world_selection import sampled_resource_events

class ResourcePredictionCycle:
    def __init__(self,base,persistent=None,feedback=None,*,draws=16,seed=11,groups=('speed','gap','queue','conflict'),feedback_groups=None,stale_adapter=None,direct_response=None):
        if type(draws)!=int or draws<1:raise ValueError('draw budget')
        attached=[model for model in (persistent,feedback,direct_response) if model is not None]
        if feedback is not None and persistent is None:raise ValueError("feedback requires persistent modes")
        for model in (base,*(m.base for m in attached)):model.require_prefix_consistent_mode_prior()
        state=base.state_dict()
        for model in (m.base for m in attached):
            s=model.state_dict()
            if set(s)!=set(state) or any(not torch.equal(s[k],state[k]) for k in state):raise ValueError('base weight identity')
            if (model.encoder.aa.k,model.local_history,model.soft_gate,model.anchor_cv,model.encoder.motion_context)!=(base.encoder.aa.k,base.local_history,base.soft_gate,base.anchor_cv,base.encoder.motion_context):raise ValueError('base architecture identity')
        self.base=base.eval();self.persistent=None if persistent is None else persistent.eval();self.feedback=None if feedback is None else feedback.eval();self.draws=draws;self.seed=seed;self.groups=groups;self.feedback_groups=feedback_groups;self.stale_adapter=stale_adapter;self.direct_response=None if direct_response is None else direct_response.eval()
    @torch.no_grad()
    def score(self,inputs,candidates,polygons,*,improved,deadline=None,forecast=None,stale_extra=None,resource_history=None,actor_ids=None,history_timing=False):
        """One scene hypothesis; all paths on the identical forecast clock.
        Return expected any-agent co-occupancy at sampled knots and temporal risk.
        Probability law is finite mean paths or empirical draws, not safety support.
        """
        start=time.perf_counter();results={};unique_worlds=0;encoded=0
        if deadline is not None and not math.isfinite(deadline):raise ValueError('score deadline')
        def expired():return deadline is not None and time.perf_counter()>=deadline
        if not candidates or expired():
            return results,dict(encoder_calls=0,candidates=0,unique_worlds=0,elapsed_s=time.perf_counter()-start,budget_exhausted=expired(),scope='DECLARED_HYPOTHESIS_SAMPLED_PREDICTION_RANKING_ONLY')
        x={k:v.detach().clone() for k,v in inputs.items()}
        if forecast not in (None,'cv','anchor','adapter','persistent_pre','direct_response') or forecast is not None and improved:raise ValueError('forecast mode')
        if (improved or forecast=='persistent_pre') and self.persistent is None:raise ValueError('persistent checkpoint required')
        if improved and self.feedback is None:raise ValueError('feedback checkpoint required')
        if forecast=='adapter' and (self.stale_adapter is None or stale_extra is None):raise ValueError('adapter checkpoint/features required')
        if forecast=='direct_response' and self.direct_response is None:raise ValueError('direct diagnostic response checkpoint required')
        z=None if forecast in ('cv','direct_response') else self.base.encode_scene(x);encoded=int(z is not None)
        if x['history'].shape[0]!=1 or not x['actor_mask'][0,0] or not polygons:raise ValueError('scene/resource roster')
        actors=[i for i in range(1,x['history'].shape[1]) if bool(x['actor_mask'][0,i])]
        if not actors:raise ValueError('no queried actor')
        history={}
        if resource_history is not None:
            if actor_ids is None or len(actor_ids)!=x['history'].shape[1] or len(set(actor_ids))!=len(actor_ids):raise ValueError('history actor identity')
            for row in resource_history['rows']:
                context,aid,rid=row['key']
                if context!=resource_history['context_id'] or row['cutoff']!=str(resource_history['tick']) or (aid,rid) in history:raise ValueError('history binding')
                history[aid,rid]=row['joint_states']
            if any((actor_ids[i],rid) not in history for i in actors for rid in polygons):raise ValueError('history roster')
            from .rolling_resource_history import sampled_reentry_overlap_bits
        for key,c in candidates.items():
            assignment_receipt=None
            if expired():break
            if c.shape!=(*x['dt'].shape,3) or not torch.allclose(c[...,2],x['dt']) or not torch.isfinite(c).all():raise ValueError('candidate clock')
            if forecast=='cv':
                from .rea_encoder import current_anchor
                a=current_anchor(x);xy=(a[:,:,None,:2]+a[:,:,None,4:6]*x['dt'][:,None,:,None])[:,None].clone();xy[:,:,0]=c[:,None,:,:2];weights=[1.]
            elif forecast=='direct_response':
                p=self.direct_response(x,c);encoded+=1;xy=p['xy'].clone();xy[:,:,0]=c[:,None,:,:2];weights=p['logits'][0].double().softmax(-1).tolist()
            elif improved or forecast=='persistent_pre':
                p=self.persistent.decode_candidate(x,z,c,feature_groups=self.groups);prop,sample=sample_joint_assignments(p,draws=self.draws,seed=self.seed)
                if improved:
                    r=self.feedback.refine_worlds(x,c,prop,encoded=z,feature_groups=self.feedback_groups)
                    if r['assignments']!=sample['assignments']:raise ValueError('sample identity')
                    xy=r['xy']
                else:xy=torch.stack([row['xy'] for row in prop['worlds']])[None]
                weights=sample['empirical_weights'];assignment_receipt=dict(assignments=sample['assignments'],counts=sample['counts'],seed=sample['seed'])
            else:
                p=self.base.decode_candidate(x,z,c)
                if forecast=='adapter':p=self.stale_adapter.correct(x,stale_extra,p)
                xy=p['xy'].clone();xy[:,:,0]=c[:,None,:,:2];weights=p['logits'][0].double().softmax(-1).tolist()
            unique_worlds+=len(weights);ev=sampled_resource_events(xy,x,polygons,[0]+actors,heading_policy='velocity_proxy');H=c.shape[1];risk=0.;peak=0.;event=0.;reentry_upper=0.;reentry_fraction=0.;other_occupancy={rid:[0.]*H for rid in polygons}
            for k,w in enumerate(weights):
                # Union across resources and other actors at each knot, no sum of
                # marginal probabilities and no independence assumption.
                bits=[any(ev[f'resource:{rid}:0']['sampled_occupancy'][k][j] and any(ev[f'resource:{rid}:{i}']['sampled_occupancy'][k][j] for i in actors) for rid in polygons) for j in range(1,H+1)]
                risk+=w*sum(bits)/H;event+=w*any(bits)
                for rid in polygons:
                    for j in range(1,H+1):
                        other_occupancy[rid][j-1]+=w*any(ev[f'resource:{rid}:{i}']['sampled_occupancy'][k][j] for i in actors)
                if resource_history is not None:
                    # Upper possibility of a sampled future re-entry coinciding
                    # with ego use; public history, not estimated current contact.
                    overlap=[False]*H
                    for rid in polygons:
                        ego_bits=ev[f'resource:{rid}:0']['sampled_occupancy'][k][1:]
                        for i in actors:
                            future=ev[f'resource:{rid}:{i}']['sampled_occupancy'][k][1:]
                            bits2=sampled_reentry_overlap_bits(history[actor_ids[i],rid],future,ego_bits)
                            overlap=[a or b for a,b in zip(overlap,bits2)]
                    reentry_upper+=w*any(overlap);reentry_fraction+=w*sum(overlap)/H
            # Time aligned sampled center distance proxy (not collision).
            dist=(xy[:,:,1:]-c[:,None,None,:,:2]).norm(dim=-1);mask=x['actor_mask'][0,1:];dist=dist[:,:,mask];d=dist.amin(dim=(-1,-2))[0].double();proximity=float((torch.exp(-d/3)*torch.tensor(weights,dtype=torch.double,device=d.device)).sum());results[key]=dict(cooccupancy_fraction=risk,any_cooccupancy=event,proximity=proximity,reentry_overlap_upper=reentry_upper,reentry_overlap_fraction_upper=reentry_fraction,history_timing=history_timing,history_used=resource_history is not None,assignment_receipt=assignment_receipt,other_occupancy_by_resource=other_occupancy,forecast_times_s=x['dt'][0].tolist(),score=-risk-.25*event-.1*proximity-.25*(reentry_fraction if history_timing else reentry_upper))
        return results,dict(encoder_calls=encoded,candidates=len(results),unique_worlds=unique_worlds,elapsed_s=time.perf_counter()-start,budget_exhausted=expired(),scope='DECLARED_HYPOTHESIS_SAMPLED_PREDICTION_RANKING_ONLY')
