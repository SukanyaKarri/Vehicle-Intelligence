def map_damage_to_parts(damages):
    mapping={
        "dent":"body panel",
        "scratch":"paint surface",
        "crack":"strcture panel",
        "lamp broken":"headlight",
        "tire flat":"wheel",
        "glass shatter":"windshield"
    }

    parts=[]

    for d in damages:
        part=mapping.get(d['type'],"unknown part")
        parts.append(part)

    return list(set(parts))