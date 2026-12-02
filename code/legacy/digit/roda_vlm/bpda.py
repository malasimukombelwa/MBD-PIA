"""Exact processor forward, calibrated approximate BPDA backward (not exact gradients)."""
import hashlib
import torch
import torch.nn.functional as F
from PIL import Image
from .io import digest
from .vlm import PROMPT, last_hidden

class CalibratedBPDA:
    """Infer channel, normalization, crop/patch coordinates with synthetic processor probes.
    This is an APPROXIMATE backward resampler, not the exact derivative of PIL bicubic.
    Constant padded values get zero derivative. The forward is always the original processor.
    """
    version='coordinate_probe_bilinear_bpda_v1'
    def __init__(self, extractor):
        self.e=extractor
        self.shape=None
        self.fixed={}
        zero=torch.zeros(3,32,32)
        base=self.prepare(zero)
        self.template=base
        self.shape=tuple(base['pixel_values'].shape)
        b=base['pixel_values'].float().cpu().flatten()
        responses=[]
        for c in range(3):
            probe=zero.clone();probe[c]=1
            responses.append(self.prepare(probe)['pixel_values'].float().cpu().flatten()-b)
        response=torch.stack(responses)
        magnitude,channel=response.abs().max(0)
        active=magnitude>1e-5
        slope=response.sum(0)
        offchannel=response.abs().sum(0)-magnitude
        if active.any() and (offchannel[active]/magnitude[active]).max()>0.01:
            raise RuntimeError('Processor mixes RGB channels: this BPDA surrogate is unsupported.')
        assert active.any() and torch.isfinite(slope).all()
        ramp=torch.linspace(0,1,32)
        rx=ramp[None,None,:].expand(3,32,32)
        ry=ramp[None,:,None].expand(3,32,32)
        xx=self.prepare(rx)['pixel_values'].float().cpu().flatten()
        yy=self.prepare(ry)['pixel_values'].float().cpu().flatten()
        safe=torch.where(active,slope,torch.ones_like(slope))
        gx=((xx-b)/safe).clamp(0,1)*2-1
        gy=((yy-b)/safe).clamp(0,1)*2-1
        self.grid=torch.stack([gx,gy],-1).reshape(1,1,-1,2)
        self.channel=channel
        self.base=b
        self.slope=slope
        self.signature=digest(dict(version=self.version,shape=self.shape,
            arrays=[hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in [b,slope,channel,gx,gy]]))
        print(extractor.key,'BPDA processor shape',self.shape,'active scalars',int(active.sum()))

    def prepare(self,x):
        image=Image.fromarray((x.detach().float().cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype('uint8'))
        messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':PROMPT}]}]
        inputs=dict(self.e.processor.apply_chat_template(messages,add_generation_prompt=True,
            tokenize=True,return_dict=True,return_tensors='pt'))
        assert 'pixel_values' in inputs and 'attention_mask' in inputs
        # All token/shape/mask inputs must stay invariant for fixed-size images.
        if self.shape is not None:
            assert tuple(inputs['pixel_values'].shape)==self.shape,'Image-dependent processor topology.'
            assert inputs.keys()==self.template.keys()
            for k,v in inputs.items():
                if k=='pixel_values':continue
                ref=self.template[k]
                if torch.is_tensor(v):assert torch.equal(v.cpu(),ref.cpu()),f'Image-dependent metadata: {k}'
                else:assert digest(v)==digest(ref),f'Image-dependent metadata: {k}'
        return inputs

    def surrogate(self,x):
        sampled=F.grid_sample(x[None].float().cpu(),self.grid,mode='bilinear',
                              padding_mode='border',align_corners=True)[0,:,0,:]
        values=sampled.gather(0,self.channel[None])[0]
        return (self.base+self.slope*values).reshape(self.shape).to(self.e.device)

    def encode(self,x,gradient=False):
        raw=self.prepare(x)
        exact=raw['pixel_values'].to(self.e.device,dtype=self.e.dtype)
        if gradient:
            approx=self.surrogate(x).to(self.e.dtype)
            # Numerically exact forward, surrogate Jacobian backward.
            raw['pixel_values']=exact+(approx-approx.detach())
        else:raw['pixel_values']=exact
        inputs={k:(v.to(self.e.device,dtype=self.e.dtype) if v.is_floating_point() else v.to(self.e.device))
                if torch.is_tensor(v) else v for k,v in raw.items()}
        out=self.e.model(**inputs,output_hidden_states=True,use_cache=False,return_dict=True)
        return last_hidden(out,inputs['attention_mask'])

