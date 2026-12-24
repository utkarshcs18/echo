from datetime import datetime, timezone
import pytest
from pydantic import ValidationError
from echo.models import Event

def test_event_rejects_unknown_role():
    with pytest.raises(ValidationError):
        Event(user_id="u1", role="robot", text="hi",
              said_at=datetime.now(timezone.utc))