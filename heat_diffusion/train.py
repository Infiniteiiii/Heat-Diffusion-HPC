"""Train a field model and evaluate the best validation checkpoint once."""
import argparse
from copy import deepcopy
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .fields import DATA, CHECKPOINT, split
from .neural import UNet, encode, physics_loss
from .spectral import metrics


def train(args):
    with np.load(DATA) as data:
        x,scale = encode(data["rows"],data["rates"])
        y = torch.from_numpy(data["fields"])[:,None]
        seed = int(data["seed"])
    tr,va,te = split(len(x))
    device = torch.device(args.device)
    out = CHECKPOINT.parent
    if args.variant:
        out = out / args.variant
    checkpoint = out / CHECKPOINT.name
    out.mkdir(exist_ok=True)
    tracker = None
    if args.track:
        import mlflow as tracker
        tracker.set_tracking_uri(f"sqlite:///{(out/'runs.db').as_posix()}")
        tracker.set_experiment("Thermal Lab")

    def loader(ix,shuffle=False):
        return DataLoader(TensorDataset(x[ix],scale[ix],y[ix]),batch_size=args.batch,
                          shuffle=shuffle,pin_memory=device.type=="cuda")

    @torch.inference_mode()
    def evaluate(model,ix):
        model.eval()
        pred = torch.cat([(model(a.to(device)).cpu()*s) for a,s,_ in loader(ix)])
        return metrics(pred[:,0].numpy(),y[ix,0].numpy())

    def run(lr,width,trial=None):
        torch.manual_seed(args.seed)
        model = UNet(width).to(device)
        optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=2)
        history = []
        best = float("inf")
        best_state = None
        budget = min(args.epochs,args.trial_epochs) if trial and args.trial_epochs else args.epochs
        for epoch in range(budget):
            model.train()
            total = 0.
            for a,s,b in loader(tr,True):
                a,s,b = (t.to(device) for t in (a,s,b))
                optimizer.zero_grad(set_to_none=True)
                rise = model(a)
                loss = torch.nn.functional.mse_loss(rise*s,b)
                if args.physics:
                    loss = loss+args.physics*physics_loss(model,a,rise)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()*len(a)
            val = evaluate(model,va)
            score = val["mae"]
            scheduler.step(score)
            log = dict(train_loss=total/tr.stop,val_mae=score,val_peak_mae=val["peak_mae"])
            history.append(log)
            print(epoch+1,log,flush=True)
            if tracker and trial is None:
                tracker.log_metrics(log,step=epoch)
            if score < best:
                best,best_epoch,best_state = score,epoch,deepcopy(model.state_dict())
            if trial is not None:
                trial.report(score,epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            if epoch-best_epoch >= 6:
                break
        model.load_state_dict(best_state)
        return model,history,best_epoch,best

    params = dict(lr=args.lr,width=args.width)
    if args.trials:
        import optuna
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=args.seed))
        def objective(trial):
            return run(trial.suggest_float("lr",1e-4,3e-3,log=True),
                       trial.suggest_categorical("width",[8,16,32]),trial)[-1]
        study.optimize(objective,n_trials=args.trials)
        params = study.best_params
        (out/"trials.json").write_text(json.dumps([
            dict(params=t.params,score=t.value,state=t.state.name) for t in study.trials]))
    config = {**vars(args),**params,"dataset_seed":seed,"count":len(x)}
    if tracker:
        tracker.start_run()
        tracker.log_params(config)
    try:
        model,history,epoch,_ = run(**params)
        test = evaluate(model,te)
        print("Held-out test",test)
        report = dict(config=config,history=history,best_epoch=epoch+1,test=test)
        path = out/"unet.json"
        path.write_text(json.dumps(report,indent=2,allow_nan=False))
        torch.save(dict(width=params["width"],state=model.cpu().state_dict()),checkpoint)
        if tracker:
            tracker.log_metrics({"test_"+k:v for k,v in test.items()})
            tracker.log_artifact(str(path))
            tracker.log_artifact(str(checkpoint))
            if args.trials:
                tracker.log_artifact(str(out/"trials.json"))
    except Exception:
        if tracker:
            tracker.end_run(status="FAILED")
        raise
    if tracker:
        tracker.end_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--width",type=int,default=16)
    parser.add_argument("--physics",type=float,default=0.)
    parser.add_argument("--trials",type=int,default=0)
    parser.add_argument("--trial-epochs",type=int,default=0,help="Limit epochs in each tuning trial")
    parser.add_argument("--variant",choices=["physics","tuned"],help="Save separately from the active model")
    parser.add_argument("--track",action="store_true")
    args = parser.parse_args()
    if min(args.epochs,args.batch,args.width,args.lr)<=0 or min(args.physics,args.trials,args.trial_epochs)<0:
        parser.error("Invalid training parameters")
    train(args)
