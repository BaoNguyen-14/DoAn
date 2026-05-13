import os

def patch():
    with open('main_server3.py', 'r', encoding='utf-8') as f:
        code = f.read()

    # 1. Imports
    code = code.replace('import websockets\nfrom websockets.server import WebSocketServerProtocol', 'import tkinter as tk')
    code = code.replace('self.clients: Set[WebSocketServerProtocol] = set()', '# self.clients removed')
    code = code.replace('state = ParkingState()', 'state = ParkingState()\napp_instance = None\nbg_loop = None')

    # 2. Broadcast
    broadcast_old = '''async def broadcast(message: dict):
    if not state.clients:
        return
    msg = json.dumps(message)
    disconnected = set()
    for client in state.clients:
        try:
            await client.send(msg)
        except websockets.exceptions.ConnectionClosed:
            disconnected.add(client)
    state.clients -= disconnected'''

    broadcast_new = '''async def broadcast(message: dict):
    if app_instance:
        app_instance.after(0, lambda: app_instance.process_broadcast(message))'''
    code = code.replace(broadcast_old, broadcast_new)

    # 3. Main loop execution
    main_ws_old = '''    # ── Start WebSocket server ────────────────────────────────
    logger.info(f"WebSocket server starting on ws://{WS_HOST}:{WS_PORT}")

    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        # Chạy song song: WebSocket server + RFID polling + IR polling
        # Khởi động ZoneScanner với kiến trúc 2 thread (Camera + Detector)
        # Warm-up tự động 45 frames — không cần calibrate() thủ công
        loop = asyncio.get_running_loop()
        scanner = ZoneScanner(on_status_change=on_slot_change)
        scanner.start(loop=loop)

        tasks = [
            asyncio.create_task(rfid_polling_loop()),
            asyncio.create_task(ir_polling_loop()),
        ]

        logger.info("🚀 Hệ thống sẵn sàng!")
        await asyncio.gather(*tasks)'''

    main_ws_new = '''    loop = asyncio.get_running_loop()
    global bg_loop
    bg_loop = loop
    
    scanner = ZoneScanner(on_status_change=on_slot_change)
    scanner.start(loop=loop)

    tasks = [
        asyncio.create_task(rfid_polling_loop()),
        asyncio.create_task(ir_polling_loop()),
    ]

    logger.info("🚀 Backend sẵn sàng!")
    await asyncio.gather(*tasks)'''
    code = code.replace(main_ws_old, main_ws_new)

    with open('main_desktop.py', 'w', encoding='utf-8') as f:
        f.write(code)
    
    print("Patch successful!")

if __name__ == '__main__':
    patch()
