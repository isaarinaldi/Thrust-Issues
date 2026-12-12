"""Ricerca della solidita a corda costante per il rotore del jet fan."""
import math
from contextlib import redirect_stdout
from io import StringIO

from machine import dimensionamento_geometrico


class ConfigurazioneEsclusa(ValueError):
    """Vincolo aerodinamico non rispettato per una singola geometria."""


def candidati(dati):
    # Limiti di sigma locale ammessi da progetta_sezioni_radiali.
    rt, rh, rm = dati["rtip"], dati["rhub"], dati["rm"]
    ar = dati["AR"]
    passo = float(dati["sigma_step"])
    if not math.isfinite(passo) or passo <= 0:
        raise ValueError("sigma_step deve essere positivo")
    c = (rt - rh) / ar
    incremento = c / (math.tau * rm)
    z_min = math.ceil(0.25 * math.tau * rt / c)
    z_max = math.floor(2.0 * math.tau * rh / c)

    for z in range(z_min, z_max + 1):
        # Con ceil, ogni sigma in (inf, sup] produce lo stesso Z.
        inf, sup = (z - 1) * incremento, z * incremento
        if sup > dati["sigma_max"]:
            continue
        # Mantieni il valore di riferimento dello YAML per il rotore iniziale.
        sigma = round(math.floor(sup / passo) * passo, 12)
        if inf < dati["sigma_prog"] < sup:
            sigma = dati["sigma_prog"]
        if not inf < sigma < sup:
            sigma = (inf + sup) / 2
        _, _, _, z_reale, _, _, eff = dimensionamento_geometrico(
            rt, rh, rm, ar, sigma
        )
        if z_reale != z:
            sigma = (inf + sup) / 2
            _, _, _, z_reale, _, _, eff = dimensionamento_geometrico(rt, rh, rm, ar, sigma)
        if z_reale != z or not math.isclose(eff, sup):
            raise RuntimeError(f"Arrotondamento incoerente per Z={z}")
        yield z, sigma


def ottimizza_solidita(dati, simula, *, solo_tabelle=False):
    """Simula ogni rotore a convergenza con la stessa procedura del main."""
    righe = []
    print("\nOTTIMIZZAZIONE SOLIDITA - perdite in J/kg, spinta in N")
    print(" Z   prog    eff    DFmax    prof    sec+g   swirl   totale   spinta  EXT")
    for z, sigma in candidati(dati):
        try:
            with redirect_stdout(StringIO()):
                r = simula(sigma)
        except ConfigurazioneEsclusa as exc:
            print(f"{z:2d} escluso: {exc}")
            continue
        except RuntimeError as exc:
            if not str(exc).startswith("Convergenza non raggiunta entro"):
                raise
            print(f"{z:2d} escluso: {exc}")
            continue
        except ValueError as exc:
            if "Convergenza della curvatura non raggiunta" not in str(exc):
                raise
            print(f"{z:2d} escluso: {exc}")
            continue

        a = r["airfoil_result"]
        p = r["rotor_performance"]
        o = r["overall_performance"]
        if a["Z"] != z or not math.isclose(a["sigma_prog"], sigma):
            raise RuntimeError(f"Il main ha cambiato la configurazione per Z={z}")
        if not o["thrust_verified"] or o["thrust_outlet"] < r["config"]["nominal_thrust"]:
            print(f"{z:2d} escluso: spinta insufficiente")
            continue
        sezioni = a["sezioni_radiali"]
        if len(sezioni) != len(r["triangles"]) or not all(s["verifica"] for s in sezioni.values()):
            print(f"{z:2d} escluso: verifica radiale fallita")
            continue
        extra = [nome for nome, s in sezioni.items() if s["sigma"] < a["sigma_min_tab"]]
        df = max(s["D"] for s in sezioni.values())
        if not math.isfinite(p["R_total"]) or p["R_total"] < 0:
            raise ValueError(f"Perdite non fisiche per Z={z}")
        righe.append(dict(Z=z, sigma_prog=sigma, sigma_eff=a["sigma_eff"],
                          DF_max=df, extra=extra, R_total=p["R_total"],
                          R_P_star=p["R_P_star"], R_sg=p["R_sg"], R_sw=p["R_sw"],
                          eta_rot=p["eta_rot"], thrust=o["thrust"], P_elec=o["P_elec"]))
        print(f"{z:2d}  {sigma:.4f}  {a['sigma_eff']:.4f}  {df:.4f} "
              f"{p['R_P_star']:7.3f} {p['R_sg']:7.3f} {p['R_sw']:7.3f} "
              f"{p['R_total']:8.3f} {o['thrust']:8.2f} {len(extra):3d}")

    interni = [r for r in righe if not r["extra"]]
    ammessi = interni if solo_tabelle else righe
    if not ammessi:
        raise RuntimeError("Nessuna configurazione ammissibile per il criterio selezionato")
    best = min(ammessi, key=lambda x: x["R_total"])
    print("EXT = numero di sezioni con estrapolazione di Lieblein")
    if interni:
        tab = min(interni, key=lambda x: x["R_total"])
        print(f"Minimo senza estrapolazioni: Z={tab['Z']}, R_total={tab['R_total']:.3f} J/kg")
    print(f"Scelta: Z={best['Z']}, sigma_prog={best['sigma_prog']:.4f}, "
          f"sigma_eff={best['sigma_eff']:.4f}, R_total={best['R_total']:.3f} J/kg")
    if best["extra"]:
        print("ATTENZIONE - estrapolazione in:", ", ".join(best["extra"]))
    return best, righe