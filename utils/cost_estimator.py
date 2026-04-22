def estimate_repair_cost(damages,severity):
    base_cost={
        "scratch":1000,
        "dent":3000,
        "crack":4000,
        "lamp broken":5000,
        "tire flat":2000,
        "glass shatter":7000
    }

    severity_multiplier={
        "minor":1,
        "moderate":1.5,
        "severe":2.5
    }

    total=0

    for d in damages:
        label=d["type"]
        sev=d["severity"]

        cost=base_cost.get(label,2000)
        cost*=severity_multiplier.get(sev,1)

        total=total+cost

    return int(total)



