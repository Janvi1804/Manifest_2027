"""
Miro REST API v2 integration for Manifest 2027.
Creates a live Miro board populated with the user's Vision Images,
Personal Affirmations, Personalized Quote, and 2026/2027 Anchors.
"""
import asyncio
import logging
from html import escape
from typing import Any, Dict, List
import aiohttp

MIRO_API_BASE = "https://api.miro.com/v2"
logger = logging.getLogger(__name__)

VISION_IMAGE_URLS: Dict[str, str] = {
    "ocean": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=700&q=80",
    "studio": "https://images.unsplash.com/photo-1497366216548-37526070297c?auto=format&fit=crop&w=700&q=80",
    "mountain": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=700&q=80",
    "city": "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?auto=format&fit=crop&w=700&q=80",
    "wellness": "https://images.unsplash.com/photo-1506126613408-eca07ce68773?auto=format&fit=crop&w=700&q=80",
    "leadership": "https://images.unsplash.com/photo-1522202176988-66273c2fd55f?auto=format&fit=crop&w=700&q=80",
    "abundance": "https://images.unsplash.com/photo-1513694203232-719a280e022f?auto=format&fit=crop&w=700&q=80",
}


async def _miro_post(
    session: aiohttp.ClientSession,
    path: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    async with session.post(f"{MIRO_API_BASE}{path}", headers=headers, json=payload) as resp:
        data = await resp.json()
        if resp.status >= 400:
            msg = data.get("message") or data.get("error") or f"Miro API error {resp.status}"
            logger.warning("Miro %s write returned %s (%s)", path.rsplit("/", 1)[-1], resp.status, data.get("code", "unknown"))
            raise RuntimeError(msg)
        return data


async def create_miro_manifestation_board(
    board_data: Dict[str, Any],
    token: str,
) -> Dict[str, Any]:
    """Create and populate a Miro board for the user's 2027 manifestation."""
    if not token:
        raise ValueError("MIRO_ACCESS_TOKEN is missing.")

    user_name = (board_data.get("user_name") or "Friend").strip()
    char_name = (board_data.get("character_name") or "2027 Chapter (Unassigned)").strip()
    p26 = (board_data.get("pride_2026") or "Still unfolding in reflection").strip()
    p27 = (board_data.get("pride_2027") or "Still unfolding in reflection").strip()
    scene = (board_data.get("movie_scene") or "").strip()
    grounding = (board_data.get("grounding_story") or "").strip()
    quote = (board_data.get("personal_quote") or f"{user_name}, what you seek in 2027 is already alive within you.").strip()
    affirmations: List[str] = board_data.get("affirmations") or [
        "I am stepping into my 2027 vision with calm certainty and grace."
    ]
    themes: List[str] = board_data.get("vision_themes") or ["studio", "ocean", "wellness", "mountain"]

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    timeout = aiohttp.ClientTimeout(total=20)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # 1. Create the Miro Board
        board_resp = await _miro_post(
            session,
            "/boards",
            headers,
            {
                "name": (f"{user_name[:25]}'s 2027 " + ("Partial " if board_data.get("partial") else "") + "Vision Board")[:60],
                "description": f"Created by Hero Voice Mirror • {char_name}",
                "policy": {"sharingPolicy": {"access": "view"}},
            },
        )
        board_id = board_resp["id"]
        view_link = board_resp.get("viewLink") or f"https://miro.com/app/board/{board_id}/"
        sharing = (board_resp.get("policy") or {}).get("sharingPolicy") or {}
        public_view_only = sharing.get("access") == "view" and not sharing.get("accessPasswordRequired")

        # 2. Build items to place on the Miro canvas
        tasks = []
        item_slots = asyncio.Semaphore(4)

        async def write_item(client, path, request_headers, payload):
            async with item_slots:
                try:
                    return await _miro_post(client, path, request_headers, payload)
                except Exception:
                    kind = path.rsplit("/", 1)[-1]
                    logger.warning("Miro export could not create an item of type %s", kind)
                    return kind

        # Title Banner Shape
        title_html = f"<p><strong>✦ {escape(user_name.upper())}'S 2027 MANIFESTATION BOARD</strong></p><p>{escape(char_name)}</p>"
        if board_data.get("partial"):
            title_html += "<p>Partial reflection · some details are still open</p>"
        if scene:
            title_html += f"<p><em>\"{escape(scene)}\"</em></p>"
        tasks.append(
            write_item(
                session,
                f"/boards/{board_id}/shapes",
                headers,
                {
                    "data": {"content": title_html, "shape": "round_rectangle"},
                    "style": {
                        "fillColor": "#eef2ff",
                        "color": "#1e1b4b",
                        "borderColor": "#6366f1",
                        "borderWidth": "2",
                        "fontSize": "18",
                        "textAlign": "center",
                        "textAlignVertical": "middle",
                    },
                    "position": {"x": 0, "y": -430, "origin": "center"},
                    "geometry": {"width": 940, "height": 130},
                },
            )
        )

        # Personalized Quote Banner
        tasks.append(
            write_item(
                session,
                f"/boards/{board_id}/shapes",
                headers,
                {
                    "data": {"content": f"<p><em>\"{escape(quote)}\"</em></p>", "shape": "round_rectangle"},
                    "style": {
                        "fillColor": "#1e1b4b",
                        "color": "#ffffff",
                        "borderColor": "#38bdf8",
                        "borderWidth": "2",
                        "fontSize": "16",
                        "textAlign": "center",
                        "textAlignVertical": "middle",
                    },
                    "position": {"x": 0, "y": -260, "origin": "center"},
                    "geometry": {"width": 940, "height": 110},
                },
            )
        )

        # 4 Vision Moodboard Images
        img_x_positions = [-360, -120, 120, 360]
        for idx, theme_key in enumerate(themes[:4]):
            img_url = VISION_IMAGE_URLS.get(theme_key, VISION_IMAGE_URLS["studio"])
            tasks.append(
                write_item(
                    session,
                    f"/boards/{board_id}/images",
                    headers,
                    {
                        "data": {"url": img_url},
                        "position": {"x": img_x_positions[idx], "y": -40, "origin": "center"},
                        "geometry": {"width": 210},
                    },
                )
            )

        # 2026 Grounding Feat & 2027 Vision Cards
        tasks.append(
            write_item(
                session,
                f"/boards/{board_id}/shapes",
                headers,
                {
                    "data": {
                        "content": f"<p><strong>2026 GROUNDING FEAT</strong></p><p>{escape(p26)}</p>",
                        "shape": "round_rectangle",
                    },
                    "style": {
                        "fillColor": "#ecfeff",
                        "color": "#0f172a",
                        "borderColor": "#06b6d4",
                        "borderWidth": "2",
                        "fontSize": "14",
                        "textAlign": "center",
                        "textAlignVertical": "middle",
                    },
                    "position": {"x": -240, "y": 190, "origin": "center"},
                    "geometry": {"width": 440, "height": 130},
                },
            )
        )
        tasks.append(
            write_item(
                session,
                f"/boards/{board_id}/shapes",
                headers,
                {
                    "data": {
                        "content": f"<p><strong>2027 AUDACIOUS VISION</strong></p><p>{escape(p27)}</p>",
                        "shape": "round_rectangle",
                    },
                    "style": {
                        "fillColor": "#faf5ff",
                        "color": "#3b0764",
                        "borderColor": "#a855f7",
                        "borderWidth": "2",
                        "fontSize": "14",
                        "textAlign": "center",
                        "textAlignVertical": "middle",
                    },
                    "position": {"x": 240, "y": 190, "origin": "center"},
                    "geometry": {"width": 440, "height": 130},
                },
            )
        )

        # Personal Affirmations as Sticky Notes
        sticky_colors = ["light_yellow", "light_pink", "light_blue", "light_green"]
        sticky_x_start = -((len(affirmations[:4]) - 1) * 230) / 2
        for idx, aff in enumerate(affirmations[:4]):
            tasks.append(
                write_item(
                    session,
                    f"/boards/{board_id}/sticky_notes",
                    headers,
                    {
                        "data": {"content": f"✦ {escape(aff)}", "shape": "square"},
                        "style": {
                            "fillColor": sticky_colors[idx % len(sticky_colors)],
                            "textAlign": "center",
                            "textAlignVertical": "middle",
                        },
                        "position": {"x": sticky_x_start + idx * 230, "y": 410, "origin": "center"},
                    },
                )
            )

        if grounding:
            tasks.append(
                write_item(
                    session,
                    f"/boards/{board_id}/sticky_notes",
                    headers,
                    {
                        "data": {"content": f"Grounding Proof: {escape(grounding)}", "shape": "rectangle"},
                        "style": {
                            "fillColor": "violet",
                            "textAlign": "center",
                            "textAlignVertical": "middle",
                        },
                        "position": {"x": 0, "y": 620, "origin": "center"},
                    },
                )
            )

        facet_labels = {
            "meaning_horizon": "Meaning and horizon",
            "people_authority": "People and authority",
            "time_energy": "Time and energy",
            "thinking_habits": "Thinking habits",
            "unknowns_edges": "Unknowns and edges",
            "friction_reality": "Friction and reality",
        }
        facets = board_data.get("facets") or {}
        notes = [(label, facets.get(key)) for key, label in facet_labels.items()] if isinstance(facets, dict) else []
        notes.append(("What you asked for", board_data.get("requests")))
        words = board_data.get("emotion_words") or []
        if isinstance(words, list):
            notes.append(("Words for how it felt", ", ".join(word for word in words if isinstance(word, str))))
        for index, (label, value) in enumerate((label, value) for label, value in notes if isinstance(value, str) and value.strip()):
            tasks.append(write_item(
                session, f"/boards/{board_id}/sticky_notes", headers, {
                    "data": {"content": f"<p><strong>{label}</strong></p><p>{escape(value[:1200])}</p>", "shape": "rectangle"},
                    "position": {"x": -280 if index % 2 == 0 else 280, "y": 860 + (index // 2) * 200, "origin": "center"},
                    "style": {"fillColor": "light_blue", "textAlign": "left"},
                }
            ))

        results = await asyncio.gather(*tasks)
        failed_item_types = [result for result in results if isinstance(result, str)]

        return {
            "board_id": board_id,
            "view_link": view_link,
            "public_view_only": public_view_only,
            "embed_url": f"https://miro.com/app/live-embed/{board_id}/?embedMode=view_only_without_ui",
            "items_created": len(tasks) - len(failed_item_types),
            "items_expected": len(tasks),
            "failed_item_types": failed_item_types,
        }
