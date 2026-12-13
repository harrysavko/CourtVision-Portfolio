"""Visual styling for research charts, without changing their data or geometry."""


def style_chart(fig):
    surface, border, grid = "#111C33", "#22314F", "#1F2C47"
    text, muted = "#E6ECF5", "#93A3BD"
    font = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fig.update_layout(
        paper_bgcolor=surface,
        font=dict(family=font, color=text, size=12),
        title=dict(font=dict(size=14, color=text)),
        legend=dict(font=dict(color=text), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#16233F", bordercolor=border, font=dict(family=font, color=text)),
    )
    # Retain explicit court backgrounds and axis geometry; style only unassigned backgrounds.
    if fig.layout.plot_bgcolor is None:
        fig.update_layout(plot_bgcolor=surface)
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont=dict(color=muted), title_font=dict(color=muted))
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont=dict(color=muted), title_font=dict(color=muted))
    return fig
