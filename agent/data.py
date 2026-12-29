
from datetime import date, timedelta


def _relative_date(days_offset: int) -> str:
    """Return an ISO YYYY-MM-DD date offset from today (negative = past, positive = future)."""
    return (date.today() + timedelta(days=days_offset)).isoformat()


users_data = {
    "user123": {
        "book": {
            "price": 23,
            "date": _relative_date(-11)
        },
        "pen": {
            "price": 7,
            "date": _relative_date(-13)
        }
    },
    "user124": {
        "notebook": {
            "price": 12,
            "date": _relative_date(-10)
        }
    },
    "user125": {
        "pencil": {
            "price": 3,
            "date": _relative_date(-2)
        },
        "ruler": {
            "price": 5,
            "date": _relative_date(-22)
        }
    },
    "user126": {
        "backpack": {
            "price": 45,
            "date": _relative_date(-14)
        },
        "water_bottle": {
            "price": 18,
            "date": _relative_date(-83)
        },
        "lunch_box": {
            "price": 14,
            "date": _relative_date(-6)
        }
    },
    "user127": {
        "eraser": {
            "price": 2,
            "date": _relative_date(-6)
        }
    },
    "user128": {
        "stapler": {
            "price": 11,
            "date": _relative_date(-6)
        },
        "highlighter": {
            "price": 4,
            "date": _relative_date(-6)
        }
    },
    "user129": {
        "calculator": {
            "price": 29,
            "date": _relative_date(-22)
        },
        "folder": {
            "price": 6,
            "date": _relative_date(9)
        },
        "usb_drive": {
            "price": 16,
            "date": _relative_date(-81)
        }
    },
    "user130": {
        "headphones": {
            "price": 35,
            "date": _relative_date(-6)
        }
    },
    "user131": {
        "desk_lamp": {
            "price": 28,
            "date": _relative_date(-12)
        },
        "mouse": {
            "price": 20,
            "date": _relative_date(-12)
        }
    },
    "user132": {
        "sketchbook": {
            "price": 17,
            "date": _relative_date(-2)
        },
        "paintbrush": {
            "price": 9,
            "date": _relative_date(-1)
        },
        "canvas": {
            "price": 25,
            "date": _relative_date(-78)
        }
    }
}

#print(users_data["user123"])