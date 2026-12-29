from habitus.model_client import ChatRequest, PreparedChatRequest


def prepare_chat_request(request: ChatRequest, *, stream: bool) -> PreparedChatRequest:
    return PreparedChatRequest(
        request=request,
        body=b"{}",
        model_visible_body=b"{}",
        reserved_output_tokens=request.max_output_tokens or 0,
        stream=stream,
    )


__all__ = ["prepare_chat_request"]
