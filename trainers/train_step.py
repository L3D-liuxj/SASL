import torch
from models.ssl import vls, hbs

def _run_ssl_step(batch, model, args, lookup, criterion, device, condition, domain):
    """Run enabled self-supervised tasks on one domain batch."""
    if args.train_mode == "sup":
        return {}
    coord = batch["coord"].to(device)
    feat = batch["feat"].to(device)
    losses = {}
    batch_size = coord.shape[0]

    if getattr(args, f"VLS_on_{domain}", False):
        vls_coord, vls_label,_ = vls.vls_input(coord.clone())
        vls_input = {
            "coord": vls_coord,
            "feat": feat,
            "height": None,
            "condition": condition,
        }
        vls_logits = model(vls_input)
        loss_vls, acc_vls = vls.calc_loss(args, vls_logits["vls"], vls_label, criterion)
        loss_vls.backward()
        losses["VLS"] = loss_vls.item() * batch_size
        losses["VLS_acc"] = acc_vls.item() * batch_size

    if getattr(args, f"HBS_on_{domain}", False):
        hbs_coord, hbs_label, _ = hbs.hbs_input(coord.clone())

        hbs_input = {
            "coord": hbs_coord,
            "feat": feat,
            "height": None,
            "condition": condition,
        }
        hbs_logits = model(hbs_input)
        loss_hbs, acc_hbs = hbs.calc_loss(args,hbs_logits["hbs"],hbs_label,criterion)
        loss_hbs.backward()
        losses["HBS"] = loss_hbs.item() * batch_size
        losses["HBS_acc"] = acc_hbs.item() * batch_size

    return losses

def run_source_step(batch, model, args, lookup, criterion, criterion_reg, device, alpha=None):
    """Run AGB regression and self-supervised tasks on the source batch."""
    losses = {}
    coord = batch["coord"].to(device)
    feat = batch["feat"].to(device)
    height = batch["height"].to(device)
    label = batch["label"].to(device)
    batch_size = coord.shape[0]

    if getattr(args, "Reg_on_src", True):
        model_input = {
            "coord": coord,
            "feat": feat,
            "height": height,
            "condition": "Synthetic",
        }
        outputs = model(model_input)
        loss_reg = args.Reg_weight * criterion_reg(
            outputs["agb_reg"], label.unsqueeze(1)
        ).mean()
        loss_reg.backward()
        losses["AGB"] = loss_reg.item() * batch_size

    if args.train_mode in ["ssl"]:
        ssl_losses = _run_ssl_step(batch=batch,model=model,args=args,lookup=lookup,
            criterion=criterion,device=device,condition="Synthetic",domain="src",)
        losses.update(ssl_losses)


    total_loss = sum(
        value for key, value in losses.items()
        if not key.endswith("_acc")
    )

    losses = {"total": total_loss, **losses}
    return losses


def run_target_step(batch, model, args, lookup, criterion, device, alpha=None):
    """Run self-supervised tasks  on the target batch."""
    if args.train_mode == "sup":
        return {}

    losses = {}

    if args.train_mode in ["ssl"]:
        ssl_losses = _run_ssl_step(
            batch=batch,
            model=model,
            args=args,
            lookup=lookup,
            criterion=criterion,
            device=device,
            condition="Real",
            domain="trgt",
        )
        losses.update(ssl_losses)


    total_loss = sum(
        value for key, value in losses.items()
        if not key.endswith("_acc")
    )
    losses = {"total": total_loss, **losses}
    return losses

