// A player's headshot, hotlinked only when it renders (nothing is downloaded or stored):
// NBA CDN by nba_player_id, then ESPN by espn_player_id, then initials. Fixed size, so the layout doesn't jump.
// The NBA CDN answers an id it has no photo for with a grey silhouette (HTTP 200), not an error, so
// ESPN is only reached when the NBA request fails outright (blocked, offline). Used by the Player map and Trade.
import { useState } from "react";

const initials = (name: string) => name.split(/\s+/).filter(Boolean).map((w) => w[0]).slice(0, 2).join("").toUpperCase();

interface Props {
  nbaId: number | null;
  espnId: number | null;
  name: string;
  small?: boolean;          // 52 x 38 instead of 78 x 57
}

export function Headshot({ nbaId, espnId, name, small }: Props) {
  const sources = [
    ...(nbaId != null ? [`https://cdn.nba.com/headshots/nba/latest/260x190/${nbaId}.png`] : []),
    ...(espnId != null ? [`https://a.espncdn.com/i/headshots/nba/players/full/${espnId}.png`] : []),
  ];
  const [i, setI] = useState(0);
  const [loaded, setLoaded] = useState(false);
  const [w, h] = small ? [52, 38] : [78, 57];
  return (
    <div className={`map-face${small ? " face-sm" : ""}${loaded ? " has-photo" : ""}`} aria-hidden>
      {!loaded && <span className="map-initials">{initials(name)}</span>}
      {i < sources.length && (
        <img key={sources[i]} src={sources[i]} alt="" width={w} height={h} decoding="async" loading="lazy"
          referrerPolicy="no-referrer" onLoad={() => setLoaded(true)} onError={() => { setLoaded(false); setI((k) => k + 1); }} />
      )}
    </div>
  );
}
